"""
Purpose:
Detect the language of a user message for the NLP Core pipeline.

Supported languages:
- az: Azerbaijani
- en: English

This module uses a hybrid rule-based scoring system
It returns not only the detected language but also confidence and debug scores.
"""



import re 
from dataclasses import dataclass
# dataclass, Python’da küçük veri taşıyan class’ları daha kısa yazmak için kullanılır.
# Normalde şöyle uzun yazman gerekir:
# class LanguageDetectionResult:
#     def __init__(self, language, confidence, method, az_score, en_score, is_uncertain):
#         self.language = language
#         self.confidence = confidence

# Ama @dataclass ile kısa yazarsın:
# @dataclass
# class LanguageDetectionResult:
#     language: str
#     confidence: float
    


from schema import LANGUAGE_LABELS



@dataclass
class LanguageDetectionResult:
    language:str
    confidence: float
    method: str
    az_score:float
    en_score:float
    is_uncertain: bool
    

AZ_CHARS = set("əğıöüşç")


AZ_COMMON_WORDS = {
    "salam", "necəsən", "necesen", "yaxşı", "yaxsi", "mən", "men",
    "mənə", "mene", "sən", "sen", "nə", "ne", "bu", "bunu",
    "izah", "elə", "ele", "yadda", "saxla", "kömək", "komek",
    "lazımdır", "lazimdir", "qısa", "qisa", "fayl", "sənəd",
    "sened", "danışaq", "danisaq", "başla", "basla", "düzəlt",
    "duzelt", "öyrənirəm", "oyrenirem", "istəyirəm", "isteyirem",
}

EN_COMMON_WORDS = {
    "hello", "hi", "how", "are", "you", "what", "why", "when",
    "where", "who", "explain", "help", "please", "remember",
    "short", "answer", "code", "file", "summary", "project",
    "data", "dataset", "plan", "write", "make", "create",
    "tell", "show", "fix", "error", "function", "class",
}



def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text



def tokenize(text: str) -> list[str]:
# Bu fonksiyon string alır, geriye string listesi döndürür.

    return re.findall(r"\b\w+\b", text, flags=re.UNICODE)
# (re.findall(...)) Metin içinde pattern’e uyan bütün parçaları bulur ve liste yapar.

# Bu pattern “kelime” yakalar:
# \b   → kelime sınırı
# \w+  → bir veya daha fazla harf/rakam/alt çizgi
# \b   → kelime sınırı

# flags=re.UNICODE
# Azerbaycanca karakterleri de kelime gibi görmesine yardım eder:



def calculate_language_scores(text: str) -> tuple[float, float]:
    tokens = tokenize(text)

    az_score = 0.0
    en_score = 0.0
    
    for char in text:
        if char in AZ_CHARS:
            az_score += 2.5

    for token in tokens:
        if token in AZ_COMMON_WORDS:
            az_score += 1.5
                
        if token in EN_COMMON_WORDS:
            en_score += 1.5

        
    az_phrases = [
        "yadda saxla",
        "mənə qısa",
        "bunu izah",
        "başa sal",
        "kömək lazımdır",
    ]

    en_phrases = [
        "how are you",
        "please explain",
        "remember that",
        "short answer",
        "help me",
    ]

    for phrase in az_phrases:
        if phrase in text:
            az_score += 3.0

    for phrase in en_phrases:
        if phrase in text:
            en_score += 3.0
            
    return az_score, en_score


def calculate_confidence(az_score: float, en_score:float) -> float:
    total_score = az_score + en_score

    if total_score == 0:
        return 0.50
    
    diff = abs(az_score - en_score)
    confidence = diff / total_score
    # confidence burada “hangi dil daha baskın?” sorusunu ölçüyor


    confidence = round(confidence, 2)

    return confidence



def detect_language(text: str) -> LanguageDetectionResult:
    clean_text = normalize_text(text)

    az_score, en_score = calculate_language_scores(clean_text)

    confidence = calculate_confidence(az_score, en_score)

    if az_score > en_score:
        language = "az"
    elif en_score > az_score:
        language = 'en'

    else:
        language = "az"


    is_uncertain = confidence < 0.30

    if language not in LANGUAGE_LABELS:
        language = "az"
        is_uncertain = True

    return LanguageDetectionResult(
            language=language,
            confidence=confidence,
            method="hybrid_rule_based",
            az_score=az_score,
            en_score=en_score,
            is_uncertain=is_uncertain
        )



def detect_language_label(text: str) -> str:
    result = detect_language(text)
    return result.language


def main() -> None:
    sample_messages = [
        "salam necesen",
        "mənə qısa cavab ver",
        "bu kodu izah et",
        "hello how are you",
        "please explain this code",
        "remember that I prefer short answers",
        "hi",
        "salam hello",
    ]

    for message in sample_messages:
        result = detect_language(message)

        print(f"Text: {message}")
        print(f"Language: {result.language}")
        print(f"Confidence: {result.confidence}")
        print(f"AZ score: {result.az_score}")
        print(f"EN score: {result.en_score}")
        print(f"Uncertain: {result.is_uncertain}")
        print("-" * 40)


if __name__ == "__main__":
    main()