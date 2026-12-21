"""Stage 3a – Rule-based detector: regular expressions for structured PII."""
import re

# Month names, full or short (e.g. "Jan" or "January"); reused by the two text-date rules below.
MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
         r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")

# (type, rule name, compiled regex) – ORDER MATTERS: earlier rules win when matches overlap.
PATTERNS = [
    ("URL",   "url",        re.compile(r"https?://\S+|www\.\S+")),                  # http(s)://... or www....
    ("EMAIL", "email",      re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),             # name@domain.tld
    ("IP",    "ipv4",       re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),              # 192.168.0.1
    ("IP",    "ipv6",       re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b")),   # 8 groups of hex
    ("IP",    "mac",        re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")),    # 00:1A:2B:3C:4D:5E
    ("DATE",  "date_iso",   re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?)?")),  # 2024-05-01(T10:30Z)
    ("DATE",  "date_num",   re.compile(r"\b\d{1,2}([/.-])\d{1,2}\1\d{4}\b")),        # 01/05/2024 (same separator twice)
    ("DATE",  "date_mdy",   re.compile(rf"\b{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b")),   # May 1st, 2024
    ("DATE",  "date_dmy",   re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\b(?:,?\s+\d{{4}}\b)?")),  # 1 May (2024)
    ("LOCATION", "gps",       re.compile(r"\[-?\d{1,3}\.\d+,\s*-?\d{1,3}\.\d+\]")),  # [41.99, 21.43] (added after dev)
    ("LOCATION", "apt_suite", re.compile(r"\b(?:Apt\.?|Suite|Unit)\s+\d+\b")),        # Apt. 12 / Suite 709 (added after dev)
    ("ID",    "iban",       re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")),         # country code + 2 digits + account
    ("ID",    "eth_wallet", re.compile(r"\b0x[a-fA-F0-9]{40}\b")),                    # Ethereum address
    ("ID",    "btc_ltc",    re.compile(r"\b[13LM][A-Za-z0-9]{25,40}\b")),             # Bitcoin / Litecoin address
    ("ID",    "vin",        re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")),                  # vehicle number (no I, O, Q)
    ("ID",    "imei",       re.compile(r"\b\d{2}-\d{6}-\d{6}-\d\b")),                 # phone IMEI 06-184755-866851-3
    ("ID",    "ssn",        re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b")),              # 123-45-6789
    ("ID",    "card",       re.compile(r"\b\d{4}(?:[ -]\d{4}){3}\b")),                # 4532 7891 0012 3456
    ("ID",    "long_number",re.compile(r"\b\d{8,19}\b")),                             # 8-19 plain digits: account/card numbers
    ("PHONE", "phone",      re.compile(r"(?<!\w)(?:\+|\()?\d[\d\s\-./()]{6,}\d(?!\w)")),  # last: very general, checked below
]

TRAILING = ".,;:!?)]}\"'"     # punctuation that belongs to the sentence, not to a URL


def _looks_like_phone(value):
    """A phone has 7–15 digits and at least one separator (pure digit strings are IDs)."""
    digits = sum(c.isdigit() for c in value)
    return 7 <= digits <= 15 and not value.isdigit()


def regex_spans(text):
    """Return a list of predicted PII spans: {start, end, type, rule, source}."""
    spans = []
    for ptype, rule, rx in PATTERNS:                  # rules are tried in priority order
        for m in rx.finditer(text):
            start, end = m.start(), m.end()
            if ptype == "URL":                        # don't swallow the full stop after a URL
                while end > start and text[end - 1] in TRAILING:
                    end -= 1
            if ptype == "PHONE" and not _looks_like_phone(text[start:end]):
                continue                              # too few/many digits or no separator: not a phone
            if any(start < s["end"] and s["start"] < end for s in spans):
                continue                              # already covered by a higher-priority rule
            spans.append({"start": start, "end": end, "type": ptype, "rule": rule, "source": "regex"})
    return sorted(spans, key=lambda s: s["start"])    # return in reading order


def detect(df):
    """Add a 'regex_spans' column to a documents table."""
    df = df.copy()
    df["regex_spans"] = df["text"].apply(regex_spans)
    return df