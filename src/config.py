"""
Purpose:
Store project paths and common settings for the NLP Core project.
"""


from pathlib import Path


# base directory or project main folder
BASE_DIR = Path(__file__).resolve().parents[1]



# data paths
RAW_DATA_PATH = BASE_DIR / 'data' / 'raw' / 'raw_messages.csv'

CLEAN_DATA_PATH = BASE_DIR / 'data' / 'processed' / 'clean_messages.csv'

TRAIN_DATA_PATH = BASE_DIR / "data" / "splits" / "train.csv"
VALID_DATA_PATH = BASE_DIR / "data" / "splits" / "valid.csv"
TEST_DATA_PATH = BASE_DIR / "data" / "splits" / "test.csv"



# model paths
INTENT_MODEL_PATH = BASE_DIR / "models" / "intent_model.pkl"
RISK_MODEL_PATH = BASE_DIR / "models" / "risk_model.pkl"


# outputs paths
PREPROCESS_REPORT_PATH = BASE_DIR / "outputs" / "preprocessing_report.json"
INTENT_METRICS_PATH = BASE_DIR / "outputs" / "intent_metrics.json"
RISK_METRICS_PATH = BASE_DIR / "outputs" / "risk_metrics.json"
SAMPLE_OUTPUTS_PATH = BASE_DIR / "outputs" / "sample_outputs.json"



RANDOM_SEED = 17

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO = 0.15


# text settingss 
MIN_TEXT_LENGTH = 1
MAX_TEXT_LENGTH = 300