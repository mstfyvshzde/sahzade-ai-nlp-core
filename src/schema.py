"""
Purpose:
Store dataset columns, intent labels, risk labels, memory types, and assistant modes.
"""


# main_columns
ID_COLUMN = "message_id"
TEXT_COLUMN = "text"
LANGUAGE_COLUMN = "language_label"
INTENT_COLUMN = "intent_label"
RISK_LEVEL_COLUMN = "risk_level"
RISK_CATEGORY_COLUMN = "risk_category"
MEMORY_FLAG_COLUMN = "should_save_memory"
MEMORY_TYPE_COLUMN = "memory_type"
MODE_COLUMN = "selected_mode"


COLUMNS = [
    ID_COLUMN,
    TEXT_COLUMN,
    LANGUAGE_COLUMN,
    INTENT_COLUMN,
    RISK_LEVEL_COLUMN,
    RISK_CATEGORY_COLUMN,
    MEMORY_FLAG_COLUMN,
    MEMORY_TYPE_COLUMN,
    MODE_COLUMN,
]



LANGUAGE_LABELS = [
    "az",
    "en",
]

INTENT_LABELS = [
    "greeting",
    "daily_chat",
    "general_question",
    "explanation_request",
    "task_request",
    "coding_help",
    "file_question",
    "summarization",
    "memory_save",
    "memory_search",
    "planning_request",
    "dataset_analysis",
    "safety_sensitive",
    "unknown",
]


RISK_LEVELS = [
    "low",
    "medium",
    "high",
]


RISK_CATEGORIES = [
    "none",
    "money",
    "private_data",
    "password_account",
    "meeting_commitment",
    "file_sharing",
    "health",
    "legal",
    "unknown_intent",
]


MEMORY_TYPES = [
    "none",
    "preference",
    "goal",
    "project",
    "learning_progress",
    "tech_stack",
    "important_decision",
]


ASSISTANT_MODES = [
    "greeting_mode",
    "daily_chat_mode",
    "question_answer_mode",
    "explanation_mode",
    "task_mode",
    "coding_mode",
    "file_mode",
    "summary_mode",
    "memory_save_mode",
    "memory_search_mode",
    "planning_mode",
    "dataset_mode",
    "review_mode",
    "unknown_mode",
]