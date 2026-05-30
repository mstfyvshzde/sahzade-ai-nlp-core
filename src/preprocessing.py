"""
Purpose:
Clean the raw NLP Core dataset and prepare it for model training.

Input:
data/raw/raw_messages.csv

Outputs:
data/processed/clean_messages.csv
outputs/preprocessing_report.json
"""


import json
import re # metin içinde belirli desenleri bulmak ve değiştirmek için kullanılır.
import pandas as pd

from config import (
    RAW_DATA_PATH,
    CLEAN_DATA_PATH,
    PREPROCESS_REPORT_PATH,
    MIN_TEXT_LENGTH,
    MAX_TEXT_LENGTH
)

from schema import (
    ID_COLUMN,
    TEXT_COLUMN,
    LANGUAGE_COLUMN,
    INTENT_COLUMN,
    RISK_LEVEL_COLUMN,
    RISK_CATEGORY_COLUMN,
    MEMORY_FLAG_COLUMN,
    MEMORY_TYPE_COLUMN,
    MODE_COLUMN,
    COLUMNS,
    LANGUAGE_LABELS,
    INTENT_LABELS,
    RISK_LEVELS,
    RISK_CATEGORIES,
    MEMORY_TYPES,
    ASSISTANT_MODES,
)


def load_raw_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f'raw data not found')
    
    return pd.read_csv(RAW_DATA_PATH)


def validate_columns(data: pd.DataFrame) -> None:
    missing_columns = [col for col in COLUMNS if col not in data.columns]

    if missing_columns:
        raise ValueError(f'missing columns: {missing_columns}')
    

def normalize_text(text: str) -> str:
    text = str(text)

    text = text.lower()

    text = text.strip()
    
    text = re.sub(r"\s+", " ", text) # replace multiple spaces with one space
    
    text = re.sub(r"[!?\.]{2,}", "", text) # remove repeated punctuation

    return text


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    data = data[COLUMNS]

    data[ID_COLUMN] = pd.to_numeric(data[ID_COLUMN], errors='coerce')

    data = data.dropna(subset=[ID_COLUMN, TEXT_COLUMN])

    data = data.drop_duplicates(subset=[ID_COLUMN], keep='first')

    data[ID_COLUMN] = data[ID_COLUMN].astype(int)

    data[TEXT_COLUMN] = data[TEXT_COLUMN].apply(normalize_text)

    data = data[
        (data[TEXT_COLUMN].str.len() >= MIN_TEXT_LENGTH)
        & (data[TEXT_COLUMN].str.len() <= MAX_TEXT_LENGTH)
    ]


    label_columns = [
        LANGUAGE_COLUMN,
        INTENT_COLUMN,
        RISK_LEVEL_COLUMN,
        RISK_CATEGORY_COLUMN,
        MEMORY_FLAG_COLUMN,
        MEMORY_TYPE_COLUMN,
        MODE_COLUMN
    ]

    for col in label_columns:
        data[col] = data[col].astype(str).str.strip()

    data[MEMORY_FLAG_COLUMN] = data[MEMORY_FLAG_COLUMN].str.lower()

    
    # keep only valid labels
    data = data[data[LANGUAGE_COLUMN].isin(LANGUAGE_LABELS)]
    data = data[data[INTENT_COLUMN].isin(INTENT_LABELS)]
    data = data[data[RISK_LEVEL_COLUMN].isin(RISK_LEVELS)]
    data = data[data[RISK_CATEGORY_COLUMN].isin(RISK_CATEGORIES)]
    data = data[data[MEMORY_FLAG_COLUMN].isin(["true", "false"])]
    data = data[data[MEMORY_TYPE_COLUMN].isin(MEMORY_TYPES)]
    data = data[data[MODE_COLUMN].isin(ASSISTANT_MODES)]

    data = data.sort_values(by=ID_COLUMN).reset_index(drop=True)

    return data




def create_report(raw_data: pd.DataFrame, clean_data: pd.DataFrame) -> dict:

    return {
        "raw_shape": list(raw_data.shape),
        "clean_shape": list(clean_data.shape),
        "removed_rows": int(raw_data.shape[0] - clean_data.shape[0]),
        "columns": COLUMNS,
        "language_distribution": clean_data[LANGUAGE_COLUMN].value_counts().to_dict(),
        "intent_distribution": clean_data[INTENT_COLUMN].value_counts().to_dict(),
        "risk_level_distribution": clean_data[RISK_LEVEL_COLUMN].value_counts().to_dict(),
        "risk_category_distribution": clean_data[RISK_CATEGORY_COLUMN].value_counts().to_dict(),
        "memory_flag_distribution": clean_data[MEMORY_FLAG_COLUMN].value_counts().to_dict(),
        "memory_type_distribution": clean_data[MEMORY_TYPE_COLUMN].value_counts().to_dict(),
        "mode_distribution": clean_data[MODE_COLUMN].value_counts().to_dict(),
        "missing_values_after_cleaning": clean_data.isna().sum().to_dict(),
    }


def save_outputs(clean_data: pd.DataFrame, report: dict) -> None:
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREPROCESS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    clean_data.to_csv(CLEAN_DATA_PATH, index=False)
    
    with open(PREPROCESS_REPORT_PATH, 'w', encoding='utf-8') as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


def main() -> None:
    raw_dataframe = load_raw_data()

    validate_columns(raw_dataframe)

    clean_dataframe = clean_data(raw_dataframe)

    report = create_report(raw_dataframe, clean_dataframe)

    save_outputs(clean_dataframe, report)
    

    print("\nPreprocessing completed.")
    print(f"Raw shape: {raw_dataframe.shape}")
    print(f"Clean shape: {clean_dataframe.shape}")
    print(f"Clean data saved to: {CLEAN_DATA_PATH}")
    print(f"Report saved to: {PREPROCESS_REPORT_PATH}")


if __name__ == "__main__":
    main()