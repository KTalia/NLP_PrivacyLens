"""Stage 1 – Ingest: load dataset, keep English, sample, assign IDs, split dev/test."""
from datasets import load_dataset
from src import config


def load_or_run():
    """Use the saved dev/test files if they exist; otherwise create them."""
    import pandas as pd
    dev_path = config.PROCESSED_DIR / "dev.parquet"
    test_path = config.PROCESSED_DIR / "test.parquet"
    if dev_path.exists() and test_path.exists():
        print("Loading saved dev/test split from data/processed/")
        dev, test = pd.read_parquet(dev_path), pd.read_parquet(test_path)
        return apply_label_map(dev), apply_label_map(test)   # always use the current LABEL_MAP
    print("No saved split found – creating it")
    return run()


def load_raw():
    ds = load_dataset(config.DATASET_NAME, split="train")
    ds = ds.filter(lambda row: row["language"] == "en")   # brief: English only
    return ds.to_pandas()


def to_documents(df):
    """Turn raw rows into our own table: doc_id, text, gold_spans."""
    df = df.sample(n=config.SAMPLE_SIZE, random_state=config.SEED).reset_index(drop=True)
    docs = df[["source_text"]].rename(columns={"source_text": "text"})
    docs.insert(0, "doc_id", [f"doc_{i:04d}" for i in range(len(docs))])
    docs["gold_spans"] = df["privacy_mask"].apply(
        lambda mask: [{"start": int(m["start"]), "end": int(m["end"]),
                       "label": m["label"],
                       "type": config.LABEL_MAP.get(m["label"], config.OUT_OF_SCOPE)}
                      for m in mask]
    )
    return docs


def split_dev_test(docs):
    dev = docs.sample(n=config.DEV_SIZE, random_state=config.SEED)
    test = docs.drop(dev.index)
    return dev.reset_index(drop=True), test.reset_index(drop=True)


def run(save=True):
    dev, test = split_dev_test(to_documents(load_raw()))
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        dev.to_parquet(config.PROCESSED_DIR / "dev.parquet")
        test.to_parquet(config.PROCESSED_DIR / "test.parquet")
    return dev, test


def apply_label_map(df):
    """(Re)compute each gold span's type from config.LABEL_MAP, so saved files never go stale."""
    df = df.copy()
    df["gold_spans"] = df["gold_spans"].apply(
        lambda spans: [{**s, "type": config.LABEL_MAP.get(s["label"], config.OUT_OF_SCOPE)}
                       for s in spans]
    )
    return df
