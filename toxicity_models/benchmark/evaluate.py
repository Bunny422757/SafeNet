"""Compare the shipped classifier and review policy on the contrastive benchmark."""
import argparse
from collections import Counter
import json
from pathlib import Path

from comments.moderation import hybrid_classify

ROOT = Path(__file__).resolve().parent


def evaluate(rows, predictions):
    binary_correct = baseline_correct = confident_correct = 0
    policy = Counter()
    languages = {}
    pairs = {}
    for sample, prediction in zip(rows, predictions, strict=True):
        baseline = sample["predicted_binary"]
        actual = sample["expected_label"]
        score = prediction["domain_score"]
        if score is None:
            raise ValueError("The trained SafeNet head is required to evaluate the domain model.")
        adapted = "toxic" if score >= 0.5 else "neutral"
        status = prediction["moderation_status"]
        binary_correct += adapted == actual
        baseline_correct += baseline == actual
        confident_correct += status == actual
        policy[status] += 1
        language = languages.setdefault(sample["language"], Counter())
        language.update(total=1, baseline_correct=int(baseline == actual), adapted_correct=int(adapted == actual))
        language["review"] += status == "review"
        pairs.setdefault(sample["pair_id"], []).append((baseline == actual, adapted == actual))
        if prediction["auto_moderate"]:
            policy["automatic_eligible"] += 1
            policy["automatic_incorrect"] += actual != "toxic"
    return {
        "samples": len(rows),
        "binary_baseline_correct": baseline_correct,
        "binary_adapted_correct": binary_correct,
        "pairs": len(pairs),
        "baseline_pairs_correct": sum(all(row[0] for row in pair) for pair in pairs.values()),
        "adapted_pairs_correct": sum(all(row[1] for row in pair) for pair in pairs.values()),
        "policy": {
            "review": policy["review"],
            "decided": len(rows) - policy["review"],
            "decided_correct": confident_correct,
            "automatic_eligible": policy["automatic_eligible"],
            "automatic_incorrect": policy["automatic_incorrect"],
        },
        "languages": languages,
    }


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    baseline = json.loads((ROOT / "baseline_results.json").read_text(encoding="utf-8"))
    samples = baseline["sample_results"]
    results = evaluate(samples, hybrid_classify([row["text"] for row in samples]))
    report = json.dumps(results, indent=2) + "\n"
    if options.output:
        options.output.write_text(report, encoding="utf-8")
    print(report, end="")
