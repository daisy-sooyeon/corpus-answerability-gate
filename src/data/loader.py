import json
import os
import requests
import random
from typing import List, Optional
from datasets import load_dataset
from .schema import QASample, ContextPassage

def load_hotpotqa(sample_size: int = 1000, offset: int = 0) -> List[QASample]:
    print("Loading HotpotQA...")
    dataset = load_dataset("hotpot_qa", "distractor", split="validation")
    total_needed = offset + sample_size
    if len(dataset) > total_needed:
        dataset = dataset.shuffle(seed=42).select(range(total_needed))
    else:
        dataset = dataset.shuffle(seed=42)
    if offset > 0:
        dataset = dataset.select(range(offset, min(total_needed, len(dataset))))
    elif len(dataset) > sample_size:
        dataset = dataset.select(range(sample_size))

    samples = []
    for row in dataset:
        supporting_titles = set(row["supporting_facts"]["title"])
        passages = []
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
            text = " ".join(sentences)
            is_supp = title in supporting_titles
            passages.append(ContextPassage(title=title, text=text, is_supporting=is_supp))
        samples.append(QASample(
            id=row["id"],
            dataset_name="hotpotqa",
            question=row["question"],
            answer=row["answer"],
            context=passages,
            original_context_length=sum(len(p.text) for p in passages)
        ))
    return samples

def load_musique(sample_size: int = 1000, offset: int = 0) -> List[QASample]:
    print("Loading MuSiQue...")
    dataset = load_dataset("bdsaglam/musique", "answerable", split="validation")
    total_needed = offset + sample_size
    if len(dataset) > total_needed:
        dataset = dataset.shuffle(seed=42).select(range(total_needed))
    else:
        dataset = dataset.shuffle(seed=42)
    if offset > 0:
        dataset = dataset.select(range(offset, min(total_needed, len(dataset))))
    elif len(dataset) > sample_size:
        dataset = dataset.select(range(sample_size))

    samples = []
    for row in dataset:
        passages = []
        for para in row["paragraphs"]:
            passages.append(ContextPassage(
                title=para.get("title", ""),
                text=para.get("paragraph_text", para.get("text", "")),
                is_supporting=para.get("is_supporting", False)
            ))
        samples.append(QASample(
            id=row["id"],
            dataset_name="musique",
            question=row["question"],
            answer=row["answer"],
            context=passages,
            original_context_length=sum(len(p.text) for p in passages)
        ))
    return samples

def _chunk_document(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """Word-based sliding-window chunker. Returns non-empty chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    step = max(1, chunk_size - overlap)
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
        i += step
    return chunks


def load_bioasq_factoid(sample_size: Optional[int] = 1000, offset: int = 0,
                         data_dir: Optional[str] = None) -> List[QASample]:
    """
    BioASQ Task B (Factoid subtype) loader.

    Source: a flattened HF mirror (legacy107/bioasq10b-factoid, fetched via
    scripts/bioasq/fetch_bioasq_factoid.py into data/bioasq/bioasq_factoid.jsonl)
    where each question's evidence is already one joined `context` string, so
    `_chunk_document` (300-word window) splits that string into multiple
    passages instead of treating it as one undifferentiated blob. overlap=0: with
    overlap>0, ~35% of multi-chunk questions produced adjacent chunks sharing
    50 words verbatim (measured mean cosine similarity 0.92 vs ~0.50 for
    random passage pairs), which the contrastive gate's in-batch InfoNCE
    then treated as false negatives (pushing a query away from a chunk that
    is near-identical to its true positive). All resulting chunks are marked
    `is_supporting=True` (can't attribute which chunk came from which source
    document with this data), and there are no bundled distractor passages —
    `ContextModifier` supplies distractors via the shared `global_pool`
    across sampled questions, same as HotpotQA/MuSiQue.

    Has no native unanswerable label: `context_removed`
    is left at the QASample default (False) for every sample, so
    `get_loader_and_mode` pairs this with mode="passage": ContextModifier
    synthesizes the unanswerable subset via gold-passage removal, exactly
    like HotpotQA/MuSiQue/2Wiki.
    """
    data_dir = data_dir or os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "bioasq"
    )
    data_path = os.path.join(data_dir, "bioasq_factoid.jsonl")
    if not os.path.exists(data_path):
        raise RuntimeError(
            f"BioASQ-Factoid data not found at {data_path}. Generate it with:\n"
            f"  python -m scripts.bioasq.fetch_bioasq_factoid"
        )

    print("Loading BioASQ-Factoid...")
    records = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    rng = random.Random(42)
    rng.shuffle(records)
    total_needed = offset + (sample_size if sample_size is not None else 0)
    if sample_size is None:
        selected = records[offset:]
    else:
        selected = records[offset:total_needed]
        if len(selected) < sample_size:
            print(f"[Warning] BioASQ-Factoid has only {len(records)} records; "
                  f"loaded {len(selected)} (requested sample_size={sample_size}, offset={offset})")

    samples = []
    for row in selected:
        chunks = _chunk_document(row["context"], chunk_size=300, overlap=0)
        passages = [
            ContextPassage(title=f"bioasq_{row['id']}_chunk_{i}", text=c, is_supporting=True)
            for i, c in enumerate(chunks)
        ]
        samples.append(QASample(
            id=str(row["id"]),
            dataset_name="bioasq_factoid",
            question=row["question"],
            answer=row["answer"],
            context=passages,
            original_context_length=sum(len(p.text) for p in passages),
        ))
    return samples


def get_loader_and_mode(dataset: str):
    """
    Resolve (loader_callable, modifier_mode) for a dataset name.

    - hotpotqa / musique / 2wiki: dataset loader + "passage" mode (default
      ContextModifier behavior).
    - bioasq_factoid: load_bioasq_factoid + "passage" mode (no native
      unanswerable label, so ContextModifier synthesizes it the same way as
      hotpotqa/musique/2wiki).
    """
    if dataset == "hotpotqa":
        return load_hotpotqa, "passage"
    if dataset == "musique":
        return load_musique, "passage"
    if dataset == "2wiki":
        return load_2wiki, "passage"
    if dataset == "bioasq_factoid":
        return load_bioasq_factoid, "passage"
    raise ValueError(f"Unknown dataset: {dataset}")


def load_2wiki(sample_size: int = 1000, offset: int = 0) -> List[QASample]:
    print("Loading 2WikiMultihopQA...")

    cache_path = os.path.join(os.path.dirname(__file__), "..", "..", "results", "2wiki_dev.json")
    if not os.path.exists(cache_path):
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        print("Downloading 2WikiMultihopQA dev set (direct JSON)...")
        url = "https://huggingface.co/datasets/voidful/2WikiMultihopQA/resolve/main/dev.json"
        response = requests.get(url)
        response.raise_for_status()
        with open(cache_path, "wb") as f:
            f.write(response.content)

    with open(cache_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    total_needed = offset + sample_size
    if len(dataset) > total_needed:
        dataset = random.Random(42).sample(dataset, total_needed)
    elif len(dataset) > sample_size:
        dataset = random.Random(42).sample(dataset, len(dataset))
    dataset = dataset[offset:offset + sample_size]

    samples = []
    for row in dataset:
        passages = []
        supp_titles = set([f[0] for f in row.get("supporting_facts", [])])
        for ctx in row.get("context", []):
            title = ctx[0]
            if isinstance(ctx[1], list):
                text = " ".join([str(s) for s in ctx[1]])
            else:
                text = str(ctx[1])
            passages.append(ContextPassage(
                title=title,
                text=text,
                is_supporting=(title in supp_titles)
            ))
        samples.append(QASample(
            id=str(row.get("_id", row.get("id", ""))),
            dataset_name="2wiki",
            question=row["question"],
            answer=row["answer"],
            context=passages,
            original_context_length=sum(len(p.text) for p in passages)
        ))
    return samples
