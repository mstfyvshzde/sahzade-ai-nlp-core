"""
Purpose:
Train and use ML-based memory extraction models for the NLP Core project.

Input:
data/processed/clean_messages.csv

Outputs:
models/memory_model.pkl
outputs/memory_metrics.json
"""


import json
import joblib
import pandas as pd

from dataclasses import dataclass

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from config import (
    CLEAN_DATA_PATH, 
    RANDOM_SEED, 
    TEST_RATIO, 
    BASE_DIR
)

from schema import (
    TEXT_COLUMN, 
    MEMORY_FLAG_COLUMN,
    MEMORY_TYPE_COLUMN,
    MEMORY_TYPES
)

MEMORY_MODEL_PATH = BASE_DIR / "models" / "memory_model.pkl"
MEMORY_METRICS_PATH = BASE_DIR / 'outputs' / 'memory_metrics.json'


@dataclass
class MemoryExtractionResult:
    should_save: bool
    memory_type: str
    memory_content: str | None
    flag_confidence: float
    type_confidence: float
    method: str


def load_clean_data() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f'clean data not found'
        )
    
    return pd.read_csv(CLEAN_DATA_PATH)


def build_memory_model() -> Pipeline:
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer='char_wb',
                    ngram_range=(3, 5),
                    lowercase=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight='balanced',
                    random_state=RANDOM_SEED
                )
            )
        ]
    )

    return model


def safe_train_test_split(x: pd.Series, y: pd.Series) -> tuple:
    class_counts = y.value_counts()
    can_stratify = class_counts.min() >= 2

    stratify_value = y if can_stratify else None

    return train_test_split(
        x, 
        y, 
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=stratify_value
    )


def train_single_classifer(
        data: pd.DataFrame,
        target_col: str,
        labels: list[str] | None = None,
) -> tuple[Pipeline, dict]:
    x = data[TEXT_COLUMN]
    y = data[target_col]

    x_train, x_test, y_train, y_test = safe_train_test_split(x, y)

    model = build_memory_model()
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    
    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test, 
        y_pred,
        labels=labels,
        zero_division=0,
        output_dict=True
    )

    metrics = {
        "accuracy": accuracy,
        "train_size": len(x_train),
        "test_size": len(x_test),
        "labels": labels,
        "classification_report":report
    }

    return model, metrics


def train_memory_models(data: pd.DataFrame) -> tuple[dict, dict]:
    memory_flag_model, memory_flag_metrics = train_single_classifer(
        data=data,
        target_col=MEMORY_FLAG_COLUMN,
        labels=['true', 'false']
    )

    memory_type_model, memory_type_metrics = train_single_classifer(
        data=data,
        target_col=MEMORY_TYPE_COLUMN,
        labels=MEMORY_TYPES
    )

    models = {
        "memory_flag_model": memory_flag_model,
        "memory_type_model": memory_type_model
    }

    metrics = {
        "memory_flag_metrics": memory_flag_metrics,
        "memory_type_metrics": memory_type_metrics
    }

    return models, metrics


def save_model(models: dict) -> None:
    MEMORY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, MEMORY_MODEL_PATH)


def save_metrics(metrics: dict) -> None:
    MEMORY_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(MEMORY_METRICS_PATH, 'w', encoding='utf-8') as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)


def load_memory_models() -> dict:
    if not MEMORY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f'model not found'
        )
    
    return joblib.load(MEMORY_MODEL_PATH)



def get_prediction_confidence(model: Pipeline, text: str) -> float:
    probs = model.predict_proba([text])[0]
    confidence = float(probs.max())

    return round(confidence, 3)


def predict_memory(text: str, models: dict | None = None) -> MemoryExtractionResult:
    if models is None:
        models = load_memory_models()

    memory_flag_model = models['memory_flag_model']
    memory_type_model = models["memory_type_model"]

    predicted_flag = memory_flag_model.predict([text])[0]
    predicted_type = memory_type_model.predict([text])[0]

    flag_confidence = get_prediction_confidence(memory_flag_model, text)
    type_confidence = get_prediction_confidence(memory_type_model, text)

    should_save = predicted_flag == 'true'

    if not should_save:
        predicted_type = 'none'
        memory_content = None
    else:
        memory_content = text

    return MemoryExtractionResult(
        should_save=should_save,
        memory_type=predicted_type,
        memory_content=memory_content,
        flag_confidence=flag_confidence,
        type_confidence=type_confidence,
        method='tfidf_logistic_regression'
    )


def main() -> None:
    data = load_clean_data()

    models, metrics = train_memory_models(data)

    save_model(models)
    save_metrics(metrics)

    print("\nMemory training completed")
    print(f"Memory flag accuracy: {metrics['memory_flag_metrics']['accuracy']:.4f}")
    print(f"Memory type accuracy: {metrics['memory_type_metrics']['accuracy']:.4f}")
    print(f"Model saved to: {MEMORY_MODEL_PATH}")
    print(f"Metrics saved to: {MEMORY_METRICS_PATH}")

    sample_messages = [
        "yadda saxla mən qısa cavabları sevirəm",
        "mən python öyrənirəm",
        "salam necəsən",
        "bugün hava yaxşıdır",
        "mənim məqsədim güclü portfolio hazırlamaqdır",
    ]

    print("\nSample predictions:")
    for message in sample_messages:
        result = predict_memory(message, models)

        print(f"Text: {message}")
        print(f"Should save: {result.should_save}")
        print(f"Memory type: {result.memory_type}")
        print(f"Memory content: {result.memory_content}")
        print(f"Flag confidence: {result.flag_confidence}")
        print(f"Type confidence: {result.type_confidence}")
        print("-" * 40)


if __name__ == "__main__":
    main()