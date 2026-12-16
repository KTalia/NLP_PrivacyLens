from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

DATASET_NAME = "ai4privacy/pii-masking-200k"
SEED = 42            # fixed seed, so the sample is the same on every run
SAMPLE_SIZE = 800    # brief: 500–1,000 rows
DEV_SIZE = 50        # dev set: used to tune rules/threshold (also your 50 hand-checked docs)

ANONYMISE_MODE = "placeholder"   # "placeholder" (required) or "pseudonym" (optional extension)
FAKER_SEED = 42                  # so the fake names are the same on every run

NER_MODEL = "dslim/bert-base-NER"
NER_THRESHOLD = 0.7  # placeholder – will be choosen in the dev set (0.5 / 0.7 / 0.9)

# ai4privacy has ~50 fine-grained labels -> map them to the 7 types in the brief.
# Fill this in after printing the real label list (see notebook cell below).

LABEL_MAP = {
    "FIRSTNAME": "PERSON", "LASTNAME": "PERSON", "MIDDLENAME": "PERSON",
    "EMAIL": "EMAIL",
    "STREET": "LOCATION", "CITY": "LOCATION", "ZIPCODE": "LOCATION",
    "DATE": "DATE", "DOB": "DATE",
    "IBAN": "ID", "CREDITCARDNUMBER": "ID", "SSN": "ID",
    # add the phone label, company label, IPs/URLs etc. once you've seen the list
}