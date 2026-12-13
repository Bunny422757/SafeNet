"""Build the self-contained demo from public fixtures and verified reports."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "toxicity_models" / "benchmark"
ASSETS = ("index.html", "styles.css", "app.mjs", "state.mjs", "icon.png")


def read(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def metrics():
    report = read("independent_results.json")
    english = report["metrics"]["Civil Comments English"]
    telugu = report["metrics"]["Telugu script, hate-speech proxy"]
    partial = read("partial_trial.json")["metrics"]
    runtime = read("runtime_comparison.json")["median_seconds"]["batch32"]
    policy = report["policy"]["current"]
    models = [
        ("Original BERT", english["Original BERT"]),
        ("Adapted BERT", english["Current adapted BERT"]),
        ("Frozen-feature trial", english["Civil Comments frozen BERT"]),
        ("Partial fine-tuning trial", partial),
    ]
    return {
        "englishSamples": english["Current adapted BERT"]["samples"],
        "teluguSamples": telugu["Current adapted BERT"]["samples"],
        "contrastiveSamples": read("domain_results.json")["samples"],
        "models": [
            {"name": name, "accuracy": scores["accuracy"], "macroF1": scores["macro_f1"], "recall": scores["recall"]}
            for name, scores in models
        ],
        "directAccuracy": policy["direct_accuracy"],
        "reviewRate": policy["review_rate"],
        "automaticCount": policy["automatic_count"],
        "cpuBaseline": runtime["baseline"],
        "cpuOptimized": runtime["optimized"],
    }


def build(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    unexpected = {path.name for path in output.iterdir()} - {*ASSETS, "benchmark.json", ".nojekyll"}
    if unexpected:
        raise ValueError("Build destination must be empty or contain only known demo artifacts.")
    for name in ASSETS:
        copyfile(ROOT / "demo" / name, output / name)
    (output / "benchmark.json").write_text(json.dumps(metrics(), indent=2) + "\n", encoding="utf-8")
    (output / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "SafeNet")
    build(parser.parse_args().output)
