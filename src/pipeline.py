"""
Purpose:
Run the full NLP Core pipeline for a user message.

This pipeline combines:
- language detection
- intent classification
- risk classification
- memory extraction
- mode selection

Output:
A structured analysis result for the assistant router.
"""


import json 
from dataclasses import dataclass, asdict

from language_detector import detect_language 
from intent_classifier import predict_intent
from risk_classifier import predict_risk
from memory_extractor import predict_memory
from mode_selector import select_mode


@dataclass 
class NLPPipelineResult:
    original_text: str

    language:str
    language_confidence: float
    language_uncertain: bool

    intent:str
    intent_confidence: float

    risk_level: str
    risk_category: str
    level_confidence:float
    category_confidence: float
    needs_review: bool

    should_save_memory: bool
    memory_type: str
    memory_content: str | None
    memory_flag_confidence: float
    memory_type_confidence: float

    selected_mode: str
    method: str

def analyze_message(text:str) -> NLPPipelineResult:
    language_result = detect_language(text)
    intent_result = predict_intent(text)
    risk_result = predict_risk(text)
    memory_result = predict_memory(text)
    mode_result = select_mode(text)

    return NLPPipelineResult(
        original_text=text, 
        
        language=language_result.language,
        language_confidence=language_result.confidence,
        language_uncertain=language_result.is_uncertain,

        intent=intent_result.intent,
        intent_confidence=intent_result.confidence,

        risk_level=risk_result.risk_level,
        risk_category=risk_result.risk_category,
        level_confidence=risk_result.level_confidence,
        category_confidence=risk_result.category_confidence,
        needs_review=bool(risk_result.needs_review),

        should_save_memory=bool(memory_result.should_save),
        memory_type=memory_result.memory_type,
        memory_content=memory_result.memory_content,
        memory_flag_confidence=memory_result.flag_confidence,
        memory_type_confidence=memory_result.type_confidence,

        selected_mode=mode_result.selected_mode,
        method="nlp_core_pipeline",
    )



def result_to_dict(result: NLPPipelineResult) -> dict:
    return asdict(result)


def result_to_json(result: NLPPipelineResult) -> str:
    return json.dumps(
        result_to_dict(result),
        indent=4,
        ensure_ascii=False
    )



def main() -> None:
    sample_messages = [
        "salam",
        "bu kodu izah et",
        "mənim şifrəmi göndər",
        "yadda saxla mən qısa cavabları sevirəm",
        "bu mətni qısa özetlə",
        "mənə günlük plan hazırla",
    ]

    for message in sample_messages:
        result = analyze_message(message)

        print(result_to_json(result))
        print("-" * 60)


if __name__ == "__main__":
    main()