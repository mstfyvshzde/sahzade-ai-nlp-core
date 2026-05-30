"" 


import json 
import joblib # eğitilmiş modeli dosya olarak kaydetmek ve sonra geri yüklemek için kullanılır.
import pandas as pd

from dataclasses import dataclass

from sklearn.model_selection import train_test_split 
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer # text’i modele verilebilecek sayısal vektöre çevirir.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


from config import (
    CLEAN_DATA_PATH,
    INTENT_MODEL_PATH,
    INTENT_METRICS_PATH,
    RANDOM_SEED,
    TEST_RATIO
)

from schema import (
    TEXT_COLUMN,
    INTENT_COLUMN,
    INTENT_LABELS
)



# Bunun amacı: tahmin sonucunu düzenli şekilde taşımak.
@dataclass
class IntentPredictionResult:
    intent: str
    confidence: float
    method: str



def load_clean_data() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f'clean data not found: {CLEAN_DATA_PATH}'
        )
    
    return pd.read_csv(CLEAN_DATA_PATH)



# Bu fonksiyonun amacı: intent tahmini yapacak modeli kurmak
def build_intent_model() -> Pipeline: # Geriye bir Pipeline döndürür. Yani modelin işlem sırası hazır olur
# Bu pipeline iki adımdan oluşuyor:
# 1 adım: text’i sayıya çevirir.
# 2 adım: o sayısal vektöre bakıp intent tahmin eder.

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb", # Kelime yerine harf parçalarına bakar. Kısa ve hatalı yazılmış mesajlarda daha iyi çalışır
                    ngram_range=(3, 5), # 3 ile 5 harflik parçalar çıkarır.
                    lowercase=True # Bütün text’i küçük harfe çevirir.
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000, # Logistic Regression’a öğrenmek için daha fazla deneme hakkı verir
                    class_weight="balanced", # Bazı intent label’ları azsa onları da önemser. Dataset dengesizse işe yarar
                    random_state=RANDOM_SEED
                )
            )
        ]
    )

    return model


def train_intent_model(data: pd.DataFrame) -> tuple[Pipeline, dict]:
# Bu fonksiyon temizlenmiş dataset alır.

# data: pd.DataFrame
# → Girdi olarak Pandas DataFrame beklediğini gösterir.

# -> tuple[Pipeline, dict]
# → Fonksiyonun iki değer döndüreceğini gösterir:
#    1. Pipeline: eğitilmiş intent modeli
#    2. dict: accuracy ve classification report gibi metrikler

# tuple yazmamızın sebebi fonksiyonun aynı anda model ve metrics döndürmesidir.
   
    x = data[TEXT_COLUMN]
    y = data[INTENT_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_RATIO, random_state=RANDOM_SEED, stratify=y
    )

    model = build_intent_model() # Yani bu fonksiyon modeli eğitmez, sadece model yapısını hazırlar:


    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        labels=INTENT_LABELS, # Reportu bu label listesine göre hazırla.
        zero_division=0, # 0'a bölme olursa hata verme, 0 yaz
        output_dict=True
    )

    metrics = {
        "accuracy": accuracy,
        "train_size" : len(x_train),
        "test_size": len(x_test),
        "labels":INTENT_LABELS,
        'classification_report': report
    }

    return model, metrics



def save_model(model: Pipeline) -> None:
    INTENT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, INTENT_MODEL_PATH)


def save_metrics(metrics: dict) -> None:
    INTENT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(INTENT_METRICS_PATH, 'w', encoding='utf-8') as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)


def load_intent_model() -> Pipeline:
    if not INTENT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f'model not found '
        )
    
    return joblib.load(INTENT_MODEL_PATH)



def predict_intent(text: str, model: Pipeline | None = None) -> IntentPredictionResult:
# Bu fonksiyon yeni bir mesajın intent label’ını tahmin eder.

# text: str
# → Tahmin yapılacak kullanıcı mesajıdır.

# model: Pipeline | None = None
# → Eğer dışarıdan hazır model verilirse onu kullanır.
# → Eğer model verilmezse kayıtlı modeli dosyadan yükler.

# -> IntentPredictionResult
# → Tahmin sonucunu düzenli formatta döndürür:
#    intent
#    confidence
#    method

    if model is None:
        model = load_intent_model()

    predicted_intent = model.predict([text])[0]

    probs = model.predict_proba([text])[0]
    confidence = float(probs.max())

    return IntentPredictionResult(
        intent=predicted_intent,
        confidence=round(confidence, 3),
        method='tfidf_logisttic_regression'
    )



def main() -> None:
    data = load_clean_data()

    model, metrics = train_intent_model(data)

    save_model(model)

    save_metrics(metrics)

    print(f"accuracy: {metrics['accuracy']:.4f}")
    print(f'model saved t0: {INTENT_MODEL_PATH}')
    print(f'metrics saved to: {INTENT_METRICS_PATH}')

    sample_messages = [
        "salam",
        "bu kodu izah et",
        "mənim haqqımda nə yadındadır",
        "bu mətni qısa özetlə",
        "mənə günlük plan hazırla",
    ]

    print("\nSample predictions:")
    for message in sample_messages:
        result = predict_intent(message, model)
        print(f"Text: {message}")
        print(f"Intent: {result.intent}")
        print(f"Confidence: {result.confidence}")
        print("-" * 40)


if __name__ == "__main__":
    main()

    