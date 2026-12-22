# PrivacyLens

PII anonymisation with Hugging Face - course project for DS 509 Natural Language Processing (IBU Skopje).

PrivacyLens finds personal data (names, e-mails, phone numbers, addresses, IDs, ...) in text and replaces it with placeholders such as `[PERSON]`. It compares three detectors:

- **regex** - hand-written rules for structured data (e-mails, phones, dates, URLs, IDs)
- **NER** - the pre-trained model `dslim/bert-base-NER` for names, places and companies
- **combined** - both together (the final system)

It then checks how much personal data was removed (privacy) and whether the text is still useful (utility).

**Data:** 800 documents from `ai4privacy/pii-masking-200k`, split into 50 development and 750 test documents (seed 42).

> **Note:** This is a course project for educational purposes only.

## Install

Steps for Windows PowerShell. On Linux or macOS, `python3 -m venv .venv` and `source .venv/bin/activate` replace the two lines in step 2.

1. Clone the repository:

   ```
   git clone https://github.com/KTalia/NLP_PrivacyLens
   cd NLP_PrivacyLens
   ```

2. Create and activate a virtual environment (Python 3.11 or 3.12):

   ```
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install the packages. For a GPU, first install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

   ```
   pip install -r requirements.txt
   ```

## Run

The whole pipeline runs from one command:

```
python run_pipeline.py --split dev   # check run on the 50 development documents
python run_pipeline.py               # final run on the 750 test documents
```

The first run downloads the models (about 2 GB). The development run also saves the NER threshold comparison, the detector comparison and the summary of the manual label check.

You can also run the same steps one by one on the 50 development documents in [`notebooks/run_pipeline.ipynb`](notebooks/run_pipeline.ipynb).

## Where the results are saved

| What | Where |
|---|---|
| Development / test split | [`data/processed/`](data/processed/) |
| Manual check of the gold labels | [`data/annotated/dev_handcheck.csv`](data/annotated/dev_handcheck.csv) |
| Anonymised documents | [`outputs/anonymised/`](outputs/anonymised/) |
| Result tables (privacy, utility, timing, errors) | [`outputs/tables/`](outputs/tables/) |
| Charts | [`outputs/charts/`](outputs/charts/) |

## Project structure

```
NLP_PrivacyLens/
├── run_pipeline.py      ← start here: runs the whole pipeline
├── requirements.txt
├── src/                 ← one file per pipeline stage
├── notebooks/           ← development notebook: the pipeline step by step on the dev set
├── data/                ← data split and manual check
└── outputs/             ← tables, charts and anonymised text
```

[`src/pipeline.py`](src/pipeline.py) defines the pipeline. [`run_pipeline.py`](run_pipeline.py) is the single entry point that runs it from the command line and prints the results.

The pipeline has six stages. Each one is a separate file in [`src/`](src/):

| Stage | File | What it does |
|---|---|---|
| 1. Ingest | [`ingest.py`](src/ingest.py) | Loads the dataset and takes the 800-document sample |
| 2. Clean | [`clean.py`](src/clean.py) | Cleans the text and makes the data profile |
| 3. Detect | [`detect_rules.py`](src/detect_rules.py) | Regex detector |
| | [`detect_ner.py`](src/detect_ner.py) | NER detector |
| | [`detect_combined.py`](src/detect_combined.py) | Combines both detectors |
| 4. Anonymise | [`anonymise.py`](src/anonymise.py) | Replaces personal data with placeholders |
| 5. Evaluate | [`evaluate_privacy.py`](src/evaluate_privacy.py) | Precision, recall, F1 and leak rate |
| | [`evaluate_utility.py`](src/evaluate_utility.py) | Topic agreement and cosine similarity |
| 6. Store | [`pipeline.py`](src/pipeline.py) | Runs all stages and saves the results |

Other files: [`config.py`](src/config.py) holds all settings (paths, models, seed, threshold), and [`handcheck.py`](src/handcheck.py) handles the manual check of the gold labels.
