"""Stage 1 – Ingest: load dataset, keep English, sample, assign IDs, split dev/test."""
from datasets import load_dataset
from src import config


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