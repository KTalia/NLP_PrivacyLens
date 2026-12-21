# PrivacyLens

PII anonymisation with Hugging Face - course project for DS 509 Natural Language Processing (IBU Skopje).

PrivacyLens finds personal data (names, e-mails, phone numbers, addresses, IDs, ...) in text and replaces it with placeholders such as `[PERSON]`. It compares three detectors:

- **regex** - hand-written rules for structured data (e-mails, phones, dates, URLs, IDs)
- **NER** - the pre-trained model `dslim/bert-base-NER` for names, places and companies
- **combined** - both together (the final system)

It then checks how much personal data was removed (privacy) and whether the text is still useful (utility).

**Data:** 800 documents from `ai4privacy/pii-masking-200k`, split into 50 development and 750 test documents (seed 42).

## Install

Steps for Windows PowerShell. On Linux or macOS, use `source .venv/bin/activate` instead of the activation line.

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

You can also run the same steps one by one in `notebooks/run_pipeline.ipynb`.

## Where the results are saved

| What | Where |
|---|---|
| Development / test split | `data/processed/` |
| Manual check of the gold labels | `data/annotated/dev_handcheck.csv` |
| Anonymised documents | `outputs/anonymised/` |
| Result tables (privacy, utility, timing, errors) | `outputs/tables/` |
| Charts | `outputs/charts/` |

## Project structure

```
run_pipeline.py      one entry point for the whole pipeline
src/                 one file per pipeline stage
  config.py          all settings (paths, models, seed, threshold)
  ingest.py          1. load and sample the data
  clean.py           2. clean and profile the data
  detect_rules.py    3a. regex detector
  detect_ner.py      3b. NER detector
  detect_combined.py 3c. combined detector
  anonymise.py       4. replace personal data with placeholders
  evaluate_privacy.py  5a. precision, recall, F1, leak rate
  evaluate_utility.py  5b. topic agreement and cosine similarity
  handcheck.py       manual check of the gold labels
  pipeline.py        6. runs all stages and saves the outputs
notebooks/           the same pipeline step by step
data/                data split and manual check
outputs/             tables, charts and anonymised text
```
