"""Stage 3b – Transformer NER detector (Hugging Face).
Good at names, places and organisations (uses context), by design bad at
structured IDs – the opposite of the regex baseline.
"""
import torch
from transformers import pipeline
from src import config

# Model labels -> our PII types. MISC (nationalities, events, ...) is not a PII type, so it is not mapped.
NER_TO_TYPE = {"PER": "PERSON", "LOC": "LOCATION", "ORG": "ORG"}

_ner = None          # the loaded model is cached here, so it is loaded only once


def load_model():
    """Load the model once and reuse it (loading takes a few seconds)."""
    global _ner
    if _ner is None:
        _ner = pipeline("token-classification", model=config.NER_MODEL,
                        aggregation_strategy= "first",                       # merge B-/I- tokens into whole spans
                        device=0 if torch.cuda.is_available() else -1)      # 0 = GPU, -1 = CPU
    # "first": a word split into word pieces (e.g. "An" + "##sel") gets the label of its first piece
    return _ner


def raw_entities(texts, batch_size=16):
    """Run the model once and keep ALL entities with their scores (no threshold yet)."""
    results = load_model()(list(texts), batch_size=batch_size)   # 16 texts at a time on the GPU
    # Keep only what is needed: position, model label (PER/ORG/LOC/MISC) and confidence score.
    return [[{"start": int(e["start"]), "end": int(e["end"]),
              "ner_label": e["entity_group"], "score": float(e["score"])} for e in ents]
            for ents in results]


def to_spans(entities, threshold=config.NER_THRESHOLD):
    """Keep entities of a PII type whose confidence is at least the threshold."""
    # Keeping the raw entities separately means the threshold experiment (0.5 / 0.7 / 0.9)
    # can be repeated without running the model again.
    return [{"start": e["start"], "end": e["end"], "type": NER_TO_TYPE[e["ner_label"]],
             "score": e["score"], "source": "ner"}
            for e in entities if e["ner_label"] in NER_TO_TYPE and e["score"] >= threshold]


def detect(df, threshold=config.NER_THRESHOLD):
    """Add 'ner_raw' (all entities) and 'ner_spans' (filtered PII spans) columns."""
    df = df.copy()
    df["ner_raw"] = raw_entities(df["text"])
    df["ner_spans"] = df["ner_raw"].apply(lambda ents: to_spans(ents, threshold))
    return df