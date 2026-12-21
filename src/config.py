"""Central settings for the whole project.

Every other module imports its paths, model names and parameters from here, so a
setting is changed in one place only. All values were fixed on the development set
before the final test run.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent    # project folder (one level above src/)
PROCESSED_DIR = ROOT / "data" / "processed"      # saved dev/test split (Parquet files)
OUTPUT_DIR = ROOT / "outputs"                    # tables, charts and anonymised text

# ---------------------------------------------------------------- data
DATASET_NAME = "ai4privacy/pii-masking-200k"
SEED = 42            # fixed seed, so the sample is the same on every run
SAMPLE_SIZE = 800    # brief: 500–1,000 rows
DEV_SIZE = 50        # dev set: used to tune rules/threshold (also your 50 hand-checked docs)

# ---------------------------------------------------------------- anonymisation (Stage 4)
ANONYMISE_MODE = "placeholder"   # "placeholder" (required) or "pseudonym" (optional extension)
FAKER_SEED = 42                  # so the fake names are the same on every run (not used yet: for the planned "pseudonym" mode)

# ---------------------------------------------------------------- NER detector (Stage 3b)
NER_MODEL = "dslim/bert-base-NER"
NER_THRESHOLD = 0.7   # chosen on the dev set: 0.5 added only FPs, 0.9 lost PERSON/LOCATION recall

# Utility evaluation (Stage 5b)
UTILITY_CLASSIFIER = "facebook/bart-large-mnli"          # zero-shot topic classifier
TOPIC_LABELS = ["finance and banking", "health and medicine", "technology and IT",
                "law and legal matters", "education and school", "jobs and workplace",
                "business and companies", "travel and transport"]
TOPIC_TEMPLATE = "This text is about {}."               # each label is put into this sentence
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # sentence embeddings for cosine similarity



# ai4privacy has 56 fine-grained labels -> mapped to 9 PII types (7 from the brief + URL, IP).
# The 36 labels below are "in scope" and are scored in the evaluation.

LABEL_MAP = {
    # PERSON
    "FIRSTNAME": "PERSON", "MIDDLENAME": "PERSON", "LASTNAME": "PERSON",
    # EMAIL / PHONE
    "EMAIL": "EMAIL",
    "PHONENUMBER": "PHONE",
    # LOCATION
    "STREET": "LOCATION", "BUILDINGNUMBER": "LOCATION", "SECONDARYADDRESS": "LOCATION",
    "CITY": "LOCATION", "COUNTY": "LOCATION", "STATE": "LOCATION",
    "ZIPCODE": "LOCATION", "NEARBYGPSCOORDINATE": "LOCATION",
    # ORG
    "COMPANYNAME": "ORG",
    # DATE
    "DATE": "DATE", "DOB": "DATE",
    # ID (numbers, codes, credentials)
    "SSN": "ID", "IBAN": "ID", "ACCOUNTNUMBER": "ID", "CREDITCARDNUMBER": "ID",
    "CREDITCARDCVV": "ID", "PIN": "ID", "MASKEDNUMBER": "ID", "PHONEIMEI": "ID",
    "VEHICLEVIN": "ID", "VEHICLEVRM": "ID", "BITCOINADDRESS": "ID",
    "ETHEREUMADDRESS": "ID", "LITECOINADDRESS": "ID", "USERNAME": "ID", "PASSWORD": "ID",
    # URL / IP
    "URL": "URL",
    "IPV4": "IP", "IPV6": "IP", "IP": "IP", "MAC": "IP",
}
# Anything not listed above (PREFIX, AGE, GENDER, JOBTITLE, AMOUNT, ...) -> "OUT_OF_SCOPE"
# (20 labels that do not identify a person on their own; they are kept but not scored)
OUT_OF_SCOPE = "OUT_OF_SCOPE"
PII_TYPES = ["PERSON", "EMAIL", "PHONE", "LOCATION", "ORG", "DATE", "ID", "URL", "IP"]   # order used in tables
