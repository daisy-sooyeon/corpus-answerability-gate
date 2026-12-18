"""
Download BioASQ-Factoid from the third-party Hugging Face mirror legacy107/bioasq10b-factoid at the revision used
in the paper, merge its train and test partitions and write data/bioasq/bioasq_factoid.jsonl.
The loader (src/data/loader.py) samples 1,000 questions with seed 42 and splits each evidence context into
300-word passages. The data is not redistributed with this repository; check the BioASQ terms before use.

Usage: python -m scripts.data.fetch_bioasq_factoid
"""
import json
import os

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "legacy107/bioasq10b-factoid"
REVISION = "7db3f2a31ab642a683db75adb6868e133251eb71"
FILES = ["data/train-00000-of-00001-8a9ff0f440df9279.parquet", "data/test-00000-of-00001-cc766ac311400013.parquet"]
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "bioasq", "bioasq_factoid.jsonl")


def main():
    df = pd.concat([pd.read_parquet(hf_hub_download(repo_id=REPO_ID, filename=f, repo_type="dataset",
                                                    revision=REVISION)) for f in FILES], ignore_index=True)
    df = df[df["answer"].str.strip().astype(bool) & df["context"].str.strip().astype(bool)]
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(json.dumps({"id": row["id"], "question": row["question"], "answer": row["answer"],
                                "context": row["context"]}, ensure_ascii=False) + "\n")
    print(f"[Fetch] {len(df)} questions -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
