"""Stage 1 - Ingest: load dataset, keep English, sample, assign IDs, split dev/test."""
from datasets import load_dataset
from src import config
import pandas as pd

def load_or_run():
    """Return the (dev, test) split used by the pipeline.

    If data/processed/ already holds dev.parquet and test.parquet, they are loaded,
    so every run uses exactly the same 800 documents. Otherwise run() builds and
    saves the split. The PII types are refreshed from config.LABEL_MAP on load.
    """
    dev_path = config.PROCESSED_DIR / "dev.parquet"            # data/processed/dev.parquet
    test_path = config.PROCESSED_DIR / "test.parquet"
    if dev_path.exists() and test_path.exists():
        print("Loading saved dev/test split from data/processed/")
        dev, test = pd.read_parquet(dev_path), pd.read_parquet(test_path)
        return apply_label_map(dev), apply_label_map(test)   # always use the current LABEL_MAP
    print("No saved split found – creating it")
    return run()


def load_raw():
    """Download ai4privacy/pii-masking-200k and keep only the English rows.

    The dataset has a single "train" split; after filtering, 43,501 of its
    209,261 rows remain. Returns them as a pandas DataFrame.
    """
    ds = load_dataset(config.DATASET_NAME, split="train")   # downloaded once, then read from the local cache
    ds = ds.filter(lambda row: row["language"] == "en")   # brief: English only
    return ds.to_pandas()                                   # Hugging Face dataset -> pandas table


def to_documents(df):
    """Sample 800 rows and turn them into the project's own table.

    Output columns:
      doc_id     - our own ID, doc_0000 ... doc_0799
      text       - the original text (source_text)
      gold_spans - one dict per labelled PII item, built from privacy_mask:
                   start/end (character offsets), label (one of the 56
                   dataset labels) and type (one of the nine PII types,
                   or OUT_OF_SCOPE if the label is not in LABEL_MAP)
    The sample is repeatable because it uses random_state=config.SEED (42).
    """
    df = df.sample(n=config.SAMPLE_SIZE, random_state=config.SEED).reset_index(drop=True)
    docs = df[["source_text"]].rename(columns={"source_text": "text"})   # keep only the text column
    docs.insert(0, "doc_id", [f"doc_{i:04d}" for i in range(len(docs))])   # doc_0000 ... doc_0799
    docs["gold_spans"] = df["privacy_mask"].apply(
        lambda mask: [{"start": int(m["start"]), "end": int(m["end"]),
                       "label": m["label"],
                       "type": config.LABEL_MAP.get(m["label"], config.OUT_OF_SCOPE)}
                      for m in mask]
    )
    return docs


def split_dev_test(docs):
    """Split the documents into a development set (50) and a test set (750).

    The dev documents are drawn with seed 42; the test set is every remaining
    document, so no document can appear in both sets.
    """
    dev = docs.sample(n=config.DEV_SIZE, random_state=config.SEED)
    test = docs.drop(dev.index)              # everything that is not in dev
    return dev.reset_index(drop=True), test.reset_index(drop=True)


def run(save=True):
    """Build the split from scratch: load -> sample -> split -> (save).

    With save=True the result is written to data/processed/dev.parquet and
    test.parquet, which load_or_run() reuses on later runs.
    """
    dev, test = split_dev_test(to_documents(load_raw()))
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)   # create the folder if needed
        dev.to_parquet(config.PROCESSED_DIR / "dev.parquet")
        test.to_parquet(config.PROCESSED_DIR / "test.parquet")
    return dev, test


def apply_label_map(df):
    """Recompute the "type" of every gold span from the current config.LABEL_MAP.

    The saved Parquet files store the type that was valid when they were created.
    Re-applying the map on every load means a change to LABEL_MAP in config.py
    takes effect immediately, without rebuilding the split. Only "type" is
    changed; start, end and label stay the same.
    """
    df = df.copy()                           # do not change the caller's table
    df["gold_spans"] = df["gold_spans"].apply(
        lambda spans: [{**s, "type": config.LABEL_MAP.get(s["label"], config.OUT_OF_SCOPE)}
                       for s in spans]
    )
    return df
