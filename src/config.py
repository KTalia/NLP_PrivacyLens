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
NER_THRESHOLD = 0.7   # chosen on the dev set: 0.5 added only FPs, 0.9 lost PERSON/LOCATION recall

# Utility evaluation (Stage 5b)
UTILITY_CLASSIFIER = "facebook/bart-large-mnli"          # zero-shot topic classifier
TOPIC_LABELS = ["finance and banking", "health and medicine", "technology and IT",
                "law and legal matters", "education and school", "jobs and workplace",
                "business and companies", "travel and transport"]
TOPIC_TEMPLATE = "This text is about {}."
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"



# ai4privacy has 56 fine-grained labels -> mapped to 9 PII types (7 from the brief + URL, IP).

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
OUT_OF_SCOPE = "OUT_OF_SCOPE"
PII_TYPES = ["PERSON", "EMAIL", "PHONE", "LOCATION", "ORG", "DATE", "ID", "URL", "IP"]
