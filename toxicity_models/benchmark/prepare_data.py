"""Prepare versioned public evaluation data without writing comment text into reports."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re

import requests
import truststore
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from toxicity_models.transformers.bert_infer import normalize_comment

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "local_data"
SEED = 437
CIVIL = "google/civil_comments"
CIVIL_REVISION = "f2970eb3a55777454c94069077cc8d9b5866312d"
TELUGU = "mounikaiiith/Telugu-Hatespeech"
TELUGU_REVISION = "752da0b4d8c4f38c5aa77c8334c450f21ad45a60"
SPLIT_SIZES = {"test": (97320, 8), "validation": (97320, 5), "train": (1804874, 16)}


def _get(url, **params):
    response = requests.get(url, params=params, timeout=45)
    response.raise_for_status()
    return response


def _civil_block(task):
    split, offset = task
    payload = _get(
        "https://datasets-server.huggingface.co/rows", dataset=CIVIL, config="default",
        split=split, offset=offset, length=100,
    ).json()
    return [{
        "id": f"civil:{split}:{item['row_idx']}", "split": split, "language": "English",
        "text": item["row"]["text"], "label": int(item["row"]["toxicity"] >= 0.5),
        "annotation_score": item["row"]["toxicity"],
    } for item in payload["rows"] if isinstance(item["row"].get("toxicity"), (int, float))]


def key_for(text):
    return re.sub(r"[^\w]+", "", normalize_comment(text).casefold())


def deduplicate(rows, reserved=()):
    """Keep held-out rows first, remove conflicts, then remove near duplicates."""
    skip = Counter()
    groups = defaultdict(list)
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or not normalize_comment(text) or row.get("label") not in (0, 1):
            skip["invalid"] += 1
            continue
        groups[key_for(text) or normalize_comment(text)].append(row)
    exact = []
    reserved_keys = {key_for(text) or normalize_comment(text) for text in reserved}
    for key, matches in groups.items():
        if key in reserved_keys:
            skip["reserved"] += len(matches)
        elif len({row["label"] for row in matches}) > 1:
            skip["conflicting_exact_labels"] += len(matches)
        else:
            exact.append(matches[0])
            skip["exact_duplicate"] += len(matches) - 1
    if not exact:
        return [], dict(skip)
    # Character overlap catches close copy/paste variants without using label vocabulary.
    texts = [row["text"] for row in exact] + list(reserved)
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1).fit_transform(texts)
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute", radius=0.10).fit(matrix)
    discarded = set()
    for start in range(0, len(exact), 128):
        hits = neighbors.radius_neighbors(matrix[start:min(start + 128, len(exact))], return_distance=False)
        for index, near in enumerate(hits, start):
            if index in discarded:
                continue
            if any(other >= len(exact) for other in near):
                discarded.add(index)
            else:
                discarded.update(other for other in near if index < other < len(exact))
    skip["near_duplicate"] = len(discarded)
    return [row for index, row in enumerate(exact) if index not in discarded], dict(skip)


def prepare(output):
    truststore.inject_into_ssl()
    metadata = _get(f"https://huggingface.co/api/datasets/{CIVIL}").json()
    if metadata["sha"] != CIVIL_REVISION:
        raise RuntimeError("The Civil Comments revision has moved. Audit it before preparing new data.")
    rng = random.Random(SEED)
    tasks = [
        (split, block * 100)
        for split, (size, count) in SPLIT_SIZES.items()
        for block in sorted(rng.sample(range(size // 100), count))
    ]
    with ThreadPoolExecutor(max_workers=6) as executor:
        civil = [row for block in executor.map(_civil_block, tasks) for row in block]
    with (ROOT / "contrastive_benchmark.json").open(encoding="utf-8-sig") as file:
        reserved = [row["text"] for row in json.load(file)]
    local_dataset = ROOT.parent / "cleaned_shuffled_dataset.csv"
    if local_dataset.is_file():
        with local_dataset.open(encoding="utf-8-sig", newline="") as file:
            reserved.extend(row["Context_or_Example_Sentence"] for row in csv.DictReader(file))
    civil, removed = deduplicate(civil, reserved)
    print(f"Prepared {len(civil)} Civil Comments records.", flush=True)

    url = f"https://huggingface.co/datasets/{TELUGU}/resolve/{TELUGU_REVISION}/Hatespeech_test.csv"
    raw = _get(url).content
    tests = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    positives = [row for row in tests if row["Hate-Speech"].strip().lower() == "yes"]
    negatives = [row for row in tests if row["Hate-Speech"].strip().lower() == "no"]
    telugu, telugu_removed = deduplicate([
        {"id": f"telugu:{row['']}", "split": "test", "language": "Telugu script",
         "text": row["Sentence"], "label": int(row["Hate-Speech"].strip().lower() == "yes")}
        for row in positives + rng.sample(negatives, 250)
    ], reserved)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("civil", civil), ("telugu_hate", telugu)):
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        (output / f"{name}.jsonl").write_bytes(payload)
    manifest = {
        "seed": SEED, "civil_revision": CIVIL_REVISION, "civil_license": "CC0-1.0",
        "civil_split_offsets": tasks, "civil_removed": removed,
        "reserved_local_training_csv": local_dataset.is_file(),
        "civil_counts": {split: dict(Counter(row["label"] for row in civil if row["split"] == split)) for split in SPLIT_SIZES},
        "telugu_revision": TELUGU_REVISION, "telugu_license": "CC-BY-4.0",
        "telugu_source_sha256": hashlib.sha256(raw).hexdigest(), "telugu_removed": telugu_removed,
        "telugu_counts": dict(Counter(row["label"] for row in telugu)),
        "telugu_scope": "Case-control hate-speech proxy. Negative label means no annotated hate speech.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(telugu)} Telugu hate-speech proxy examples.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    prepare(parser.parse_args().output)
