## configuration file(config.py)

It stores the main project paths and common settings at one place


### main paths

- Raw dataset: `data/raw/raw_messages.csv`
- Cleaned dataset: `data/processed/clean_messages.csv`
- Train data: `data/splits/train.csv`
- Validation data: `data/splits/valid.csv`
- Test data: `data/splits/test.csv`
- Intent model: `models/intent_model.pkl`
- Risk model: `models/risk_model.pkl`
- Reports and metrics: `outputs/`

### settings

- random seed
- train / validation / test split ratios
- minimum and maximum text length




## Schema File
It stores the dataset structure and label definitions 

It defines the main dataset columns, supported languages, intent labels, risk levels, risk categories, memory types, and assistant modes


### Main components

- Dataset columns
- Language labels
- Intent labels
- Risk levels
- Risk categories
- Memory types
- Assistant modes



## data preprocessing(preprocesing.py)

It cleans the raw dataset and prepares it for model 

### Input

- `data/raw/raw_messages.csv`

### Outputs

- `data/processed/clean_messages.csv`
- `outputs/preprocessing_report.json`

### What it does

- Loads the raw message dataset
- Checks that all required columns exist
- Keeps only the correct column order
- Cleans and normalizes message text
- Removes rows with missing IDs or missing text
- Removes duplicate message IDs
- Validates language labels
- Validates intent labels
- Validates risk levels and risk categories
- Validates memory labels and assistant modes
- Saves the cleaned dataset
- Creates a preprocessing report with label distributions and missing value checks




## Language detector (language_deyector.py)

It detects whether a user message is Azerbaijani or English

It uses a hybrid rule-based scoring approach based on:

- Azerbaijani-specific characters
- common Azerbaijani words
- common English words
- phrase patterns
- confidence score

Instead of returning only a language label, it returns a detailed result containing the detected language, confidence, scores, method name, and uncertainty flag




## Intent Classifier (intenct_classidier.py)

It trains and uses an intent classification model for the project

Its main goal is to understand what the user wants from a message

### Input

- `data/processed/clean_messages.csv`

### Outputs

- `models/intent_model.pkl`
- `outputs/intent_metrics.json`

### What it does

- Loads the cleaned message dataset
- Uses the message text as input
- Uses `intent_label` as the target label
- Splits the data into train and test sets
- Converts text into numeric features using TF-IDF
- Trains a Logistic Regression classifier
- Evaluates the model with accuracy and classification report
- Saves the trained model as a `.pkl` file
- Saves evaluation metrics as a JSON file
- Provides a prediction function for new user messages

### Supported intent examples

- `greeting`
- `daily_chat`
- `general_question`
- `explanation_request`
- `task_request`
- `coding_help`
- `file_question`
- `summarization`
- `memory_save`
- `memory_search`
- `planning_request`
- `dataset_analysis`
- `safety_sensitive`
- `unknown`

### Model approach

The model uses:

- `TfidfVectorizer`
- character n-grams
- `LogisticRegression`

Character n-grams help the model understand short, noisy, and informal user messages better.

### Example

```python
predict_intent("bu kodu izah et")
```



## Risk Classifier(risk_classifer.py)

It trains and uses risk classification models for thee project

Its main goal is to detect whether a user message is safe, sensitive, or risky before the assistant generates a response

### Input

- `data/processed/clean_messages.csv`

### Outputs

- `models/risk_model.pkl`
- `outputs/risk_metrics.json`

### What it does

- Loads the cleaned message dataset
- Trains a risk level classifier
- Trains a risk category classifier
- Saves both trained models into one `.pkl` file
- Saves evaluation metrics into a JSON file
- Predicts risk level and risk category for new messages
- Marks medium and high risk messages as needing review

### Risk levels

- `low`
- `medium`
- `high`

### Risk categories

- `none`
- `money`
- `private_data`
- `password_account`
- `meeting_commitment`
- `file_sharing`
- `health`
- `legal`
- `unknown_intent`

### Model approach

The model uses:

- `TfidfVectorizer`
- character n-grams
- `LogisticRegression`

Character n-grams are useful because user messages can be short, noisy, or written informally.

### Example

```python
predict_risk("mənim şifrəmi göndər")
```



## Memory Extractor(memory_extractor.py)

It trains and uses ML-based memory extraction models for the project

Its goal is to decide whether a user message contains useful long-term memory and what type of memory it is



### Input

- `data/processed/clean_messages.csv`

### Outputs

- `models/memory_model.pkl`
- `outputs/memory_metrics.json`

### What it does

- Loads the cleaned message dataset
- Trains a memory flag classifier
- Trains a memory type classifier
- Saves both trained models into one `.pkl` file
- Saves evaluation metrics into a JSON file
- Predicts whether a new message should be saved to memory
- Predicts the memory type
- Returns a structured memory extraction result

### Memory flag

The memory flag model predicts:

- `true`
- `false`

### Memory types

The memory type model predicts:

- `none`
- `preference`
- `goal`
- `project`
- `learning_progress`
- `tech_stack`
- `important_decision`

### Model approach

The model uses:

- `TfidfVectorizer`
- character n-grams
- `LogisticRegression`

Character n-grams help the model understand short and informal messages.

### Example

```python
predict_memory("yadda saxla mən qısa cavabları sevirəm")
```


## Mode Selector (model_selector.py)

It selects the final assistant mode for a user message

It combines the outputs of several NLP Core modules:

- language detector
- intent classifier
- risk classifier
- memory extractor

### Main purpose

The mode selector decides which assistant mode should handle the user message

Instead of sending every message directly to the Llama model, this module routes the message to the correct mode

### Input

A user message as text.

### Output

A structured mode selection result containing:

- selected assistant mode
- detected language
- predicted intent
- intent confidence
- risk level
- risk category
- review status
- memory save status
- memory type
- method name

### Mode selection logic

The module follows a priority order:

1. If the message is risky, select `review_mode`
2. If the message should be saved to memory, select `memory_save_mode`
3. Otherwise, select the mode based on the predicted intent

### Supported modes

- `greeting_mode`
- `daily_chat_mode`
- `question_answer_mode`
- `explanation_mode`
- `task_mode`
- `coding_mode`
- `file_mode`
- `summary_mode`
- `memory_save_mode`
- `memory_search_mode`
- `planning_mode`
- `dataset_mode`
- `review_mode`
- `unknown_mode`

### Example

```python
select_mode("bu kodu izah et")
```


## NLP Pipeline(pipeline.py)
This file runs the full NLP Core pipeline for a user message

It combines all main NLP modules into one structured analysis flow

### Modules used

- `language_detector.py`
- `intent_classifier.py`
- `risk_classifier.py`
- `memory_extractor.py`
- `mode_selector.py`

### Main purpose

The pipeline analyzes a user message before it is sent to the final assistant system

It helps the assistant understand:

- which language the user used
- what the user wants
- whether the message is risky
- whether the message should be saved to memory
- which assistant mode should handle the message

### Input

A single user message as text.

Example:

```python
analyze_message("bu kodu izah et")
```

## Project Structure

```text
sahzade-ai-nlp-core/
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── src/
│   ├── config.py
│   ├── schema.py
│   ├── preprocessing.py
│   ├── language_detector.py
│   ├── intent_classifier.py
│   ├── risk_classifier.py
│   ├── memory_extractor.py
│   ├── mode_selector.py
│   └── pipeline.py
├── models/
├── outputs/
└── README.md
```


## How to Run

```bash
python src/preprocessing.py
python src/intent_classifier.py
python src/risk_classifier.py
python src/memory_extractor.py
python src/mode_selector.py
python src/pipeline.py
```