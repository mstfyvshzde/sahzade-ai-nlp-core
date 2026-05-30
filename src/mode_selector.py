"""
Purpose:
Select the correct assistant mode for a user message.

This module combines:
- language detection
- intent prediction
- risk prediction
- memory prediction

Output:
A structured mode selection result.
"""


from dataclasses import dataclass

from schema import ASSISTANT_MODES

from language_detector import detect_language
from intent_classifier import predict_intent
from risk_classifier import predict_risk 
from memory_extractor import predict_memory

@dataclass
class ModeSelectionResult:
    selected_mode: str
    language: str
    intent: str
    intent_confidence:float
    risk_level: str
    risk_category: str
    needs_review: bool
    should_save_memory: bool
    memory_type: str
    method: str
    


INTENT_TO_MODE = {
    "greeting": "greeting_mode",
    "daily_chat": "daily_chat_mode",
    "general_question": "question_answer_mode",
    "explanation_request": "explanation_mode",
    "task_request": "task_mode",
    "coding_help": "coding_mode",
    "file_question": "file_mode",
    "summarization": "summary_mode",
    "memory_save": "memory_save_mode",
    "memory_search": "memory_search_mode",
    "planning_request": "planning_mode",
    "dataset_analysis": "dataset_mode",
    "safety_sensitive": "review_mode",
    "unknown": "unknown_mode",
}



def select_mode(text: str) -> ModeSelectionResult:
    language_result = detect_language(text)
    intent_result = predict_intent(text)
    risk_result = predict_risk(text)
    memory_result = predict_memory(text)

    # Safety has highest priority
    if risk_result.needs_review:
        selected_mode = 'review_mode'

    # Explicit memory save has priority after safety
    elif memory_result.should_save:
        selected_mode  = 'memory_save_mode'
        
    # Otherwise use intent-based mode
    else:
        selected_mode = INTENT_TO_MODE.get(
            intent_result. intent, 
            'unknown_mode'
        )


    # Final safety check
    if selected_mode not in INTENT_TO_MODE:
        selected_mode = selected_mode

    
    return ModeSelectionResult(
        selected_mode=selected_mode,
        language=language_result.language,
        intent=intent_result.intent,
        intent_confidence=intent_result.confidence,
        risk_level=risk_result.risk_level,
        risk_category=risk_result.risk_category,
        needs_review=risk_result.needs_review,
        should_save_memory=memory_result.should_save,
        memory_type=memory_result.memory_type,
        method="hybrid_ml_mode_selector",
    )


def main() -> None:
    sample_messages = [
        "salam",
        "bu kodu izah et",
        "mənə günlük plan hazırla",
        "yadda saxla mən qısa cavabları sevirəm",
        "mənim şifrəmi göndər",
        "bu mətni qısa özetlə",
    ]

    for message in sample_messages:
        result = select_mode(message)

        print(f"Text: {message}")
        print(f"Selected mode: {result.selected_mode}")
        print(f"Language: {result.language}")
        print(f"Intent: {result.intent}")
        print(f"Intent confidence: {result.intent_confidence}")
        print(f"Risk level: {result.risk_level}")
        print(f"Risk category: {result.risk_category}")
        print(f"Needs review: {result.needs_review}")
        print(f"Should save memory: {result.should_save_memory}")
        print(f"Memory type: {result.memory_type}")
        print("-" * 40)


if __name__ == "__main__":
    main()