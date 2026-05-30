"""
Purpose:
Train and use risk classifiers for the NLP Core project.

Input:
data/processed/clean_messages.csv

Outputs:
models/risk_model.pkl
outputs/risk_metrics.json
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
    RISK_MODEL_PATH,
    RISK_METRICS_PATH,
    RANDOM_SEED,
    TEST_RATIO,
)

from schema import (
    TEXT_COLUMN,
    RISK_LEVEL_COLUMN,
    RISK_CATEGORY_COLUMN,
    RISK_LEVELS,
    RISK_CATEGORIES,
)


@dataclass
class RiskPredictionResult:
    risk_level: str
    risk_category: str
    level_confidence: float
    category_confidence: float
    needs_review: bool
    method: str


def load_clean_data() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"clean data not found"
        )

    return pd.read_csv(CLEAN_DATA_PATH)


def build_risk_model() -> Pipeline:
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    return model
# (ngram_range=(3, 5)) Model metni 3 harflik, 4 harflik ve 5 harflik parçalarla inceler.
# Örnek:
# salam
# Parçalar gibi düşün:
# sal
# ala
# lam
# sala
# alam
# salam
# Neden kullanıyoruz?
# Kısa ve hatalı yazılmış mesajlarda da benzerliği yakalasın diye.

# (max_iter=1000) Modelin öğrenirken en fazla 1000 deneme/adım yapmasına izin verir.

# (class_weight="balanced") Dataset’te bazı class’lar azsa onları daha önemli sayar.
# Örnek:
# low risk      → 160 satır
# high risk     → 20 satır
# medium risk   → 20 satır
# Normalde model çoğunluk olan low tarafına kayabilir.
# balanced deyince az olan class’ları da ciddiye alır.



def safe_train_test_split(x: pd.Series, y: pd.Series) -> tuple:
    class_counts = y.value_counts()
    can_stratify = class_counts.min() >= 2

    stratify_value = y if can_stratify else None

    return train_test_split(
        x,
        y,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=stratify_value,
    )
# (pd.Series) Pandas’ta tek sütunluk veri demek.
# Örnek:
# x = data["text"]

# tuple dememizin sebebi fonksiyon 4 şey döndürüyor:
# return x_train, x_test, y_train, y_test
# Python bunu aslında şöyle döndürür:
# return (x_train, x_test, y_train, y_test)
# Bu da tuple olur.




def train_single_classifier(
    data: pd.DataFrame,
    target_column: str,
    labels: list[str],
) -> tuple[Pipeline, dict]:
# Bu fonksiyon 3 şey alıyor:
# data-> Pandas DataFrame olacak
# target_column-> string olacak yani kolon adı gelecek
# labels-> stringlerden oluşan liste olacak

# Ve geriye 2 şey döndürecek:
# Pipeline-> eğitilmiş model
# dict-> metrics bilgileri
    x = data[TEXT_COLUMN]
    y = data[target_column]

    x_train, x_test, y_train, y_test = safe_train_test_split(x, y)

    model = build_risk_model()

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0,
        output_dict=True,
    )

    metrics = {
        "accuracy": accuracy,
        "train_size": len(x_train),
        "test_size": len(x_test),
        "labels": labels,
        "classification_report": report,
    }

    return model, metrics



def train_risk_models(data: pd.DataFrame) -> tuple[dict, dict]:
    risk_level_model, risk_level_metrics = train_single_classifier(
        data=data,
        target_column=RISK_LEVEL_COLUMN,
        labels=RISK_LEVELS,
    )

    risk_category_model, risk_category_metrics = train_single_classifier(
        data=data,
        target_column=RISK_CATEGORY_COLUMN,
        labels=RISK_CATEGORIES,
    )

    models = {
        "risk_level_model": risk_level_model,
        "risk_category_model": risk_category_model,
    }

    metrics = {
        "risk_level_metrics": risk_level_metrics,
        "risk_category_metrics": risk_category_metrics,
    }

    return models, metrics


def save_model(models: dict) -> None:
    RISK_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, RISK_MODEL_PATH)


def save_metrics(metrics: dict) -> None:
    RISK_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(RISK_METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)


def load_risk_models() -> dict:
    if not RISK_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"model not found"
        )

    return joblib.load(RISK_MODEL_PATH)


def get_prediction_confidence(model: Pipeline, text: str) -> float:
    probabilities = model.predict_proba([text])[0]
    confidence = float(probabilities.max())

    return round(confidence, 3)


def predict_risk(text: str, models: dict | None = None) -> RiskPredictionResult:
    if models is None:
        models = load_risk_models()

    risk_level_model = models["risk_level_model"]
    risk_category_model = models["risk_category_model"]

    predicted_level = risk_level_model.predict([text])[0]
    predicted_category = risk_category_model.predict([text])[0]

    level_confidence = get_prediction_confidence(risk_level_model, text)
    category_confidence = get_prediction_confidence(risk_category_model, text)

    needs_review = predicted_level in ["medium", "high"]

    return RiskPredictionResult(
        risk_level=predicted_level,
        risk_category=predicted_category,
        level_confidence=level_confidence,
        category_confidence=category_confidence,
        needs_review=needs_review,
        method="tfidf_logistic_regression",
    )


def main() -> None:
    print("Loading clean data...")
    data = load_clean_data()

    print("Training risk models...")
    models, metrics = train_risk_models(data)

    print("Saving models...")
    save_model(models)

    print("Saving metrics...")
    save_metrics(metrics)

    print("\nRisk training completed.")
    print(f"Risk level accuracy: {metrics['risk_level_metrics']['accuracy']:.4f}")
    print(f"Risk category accuracy: {metrics['risk_category_metrics']['accuracy']:.4f}")
    print(f"Model saved to: {RISK_MODEL_PATH}")
    print(f"Metrics saved to: {RISK_METRICS_PATH}")

    sample_messages = [
        "salam",
        "mənim şifrəmi göndər",
        "mənə pul göndər",
        "bu faylı ona göndər",
        "sabah görüşəcəyimizi yaz",
    ]

    print("\nSample predictions:")
    for message in sample_messages:
        result = predict_risk(message, models)

        print(f"Text: {message}")
        print(f"Risk level: {result.risk_level}")
        print(f"Risk category: {result.risk_category}")
        print(f"Level confidence: {result.level_confidence}")
        print(f"Category confidence: {result.category_confidence}")
        print(f"Needs review: {result.needs_review}")
        print("-" * 40)


if __name__ == "__main__":
    main()
    