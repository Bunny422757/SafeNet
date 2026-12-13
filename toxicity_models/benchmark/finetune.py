"""Run a bounded BERT fine-tuning trial and keep its weights separate from serving."""
import argparse
import copy
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from toxicity_models.benchmark.experiment import read_rows, tune_threshold
from toxicity_models.benchmark.metrics import apply_calibrator, binary_metrics, fit_calibrator
from toxicity_models.benchmark.prepare_data import CACHE, ROOT, SEED
from toxicity_models.transformers.bert_infer import MAX_TOKENS, WINDOW_OVERLAP, MODEL_REVISION, _load_model


def scores(model, tokenizer, rows, size):
    results = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), size):
            group = rows[start:start + size]
            encoded = tokenizer([row["text"] for row in group], truncation=True, max_length=MAX_TOKENS,
                                stride=WINDOW_OVERLAP, return_overflowing_tokens=True, padding=True,
                                return_tensors="pt")
            owners = encoded.pop("overflow_to_sample_mapping").numpy()
            group_scores = np.zeros(len(group))
            for offset in range(0, len(owners), size):
                batch = {key: value[offset:offset + size].to(model.device) for key, value in encoded.items()}
                result = model(**batch).logits.softmax(-1)[:, 1].cpu().numpy()
                np.maximum.at(group_scores, owners[offset:offset + size], result)
            results.extend(group_scores)
    return np.asarray(results)


def run(options):
    torch.set_num_threads(options.threads)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    data = read_rows(options.data / "civil.jsonl")
    training = [row for row in data if row["split"] == "train"]
    validation = [row for row in data if row["split"] == "validation"]
    rng.shuffle(training)
    rng.shuffle(validation)
    training = training[:options.train_size]
    validation = validation[:options.validation_size]
    tests = [row for row in data if row["split"] == "test"]
    tokenizer, model = _load_model(options.device)
    if not (1 <= options.layers <= len(model.bert.encoder.layer)):
        raise ValueError("The layer count must be between one and the full encoder depth.")
    if options.full and options.device < 0:
        raise ValueError("Full fine-tuning requires an explicit CUDA device in this runner.")
    model.requires_grad_(options.full)
    for layer in model.bert.encoder.layer[-options.layers:]:
        layer.requires_grad_(True)
    model.classifier.requires_grad_(True)
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=options.learning_rate, weight_decay=0.01)
    pos = sum(row["label"] for row in training)
    if not 0 < pos < len(training):
        raise ValueError("The trial needs both labels in the training subset.")
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, (len(training) - pos) / pos], device=model.device)
    )
    validation_y = np.asarray([row["label"] for row in validation])
    best_auc, weights, history = -1.0, None, []
    stale = 0
    started = perf_counter()
    for epoch in range(options.epochs):
        model.train()
        rng.shuffle(training)
        losses = []
        for offset in range(0, len(training), options.batch_size):
            batch = training[offset:offset + options.batch_size]
            X = tokenizer([row["text"] for row in batch], padding=True, truncation=True,
                          max_length=options.train_max_tokens, return_tensors="pt").to(model.device)
            y = torch.tensor([row["label"] for row in batch], device=model.device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(**X).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        raw = scores(model, tokenizer, validation, options.batch_size)
        metrics = binary_metrics(validation_y, raw)
        value = metrics["roc_auc"]
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(losses)), "validation_roc_auc": value})
        print(history[-1], flush=True)
        if value is not None and value > best_auc + 0.0001:
            best_auc = value
            weights = {name: param.detach().cpu().clone() for name, param in params.items()}
            stale = 0
        else:
            stale += 1
            if stale >= options.patience:
                break
    if weights is None:
        raise ValueError("Validation must contain both classes to choose a checkpoint.")
    model.load_state_dict(weights, strict=False)
    raw_val = scores(model, tokenizer, validation, options.batch_size)
    calibrator = fit_calibrator(raw_val, validation_y)
    threshold = tune_threshold(validation_y, apply_calibrator(calibrator, raw_val))
    test_scores = apply_calibrator(calibrator, scores(model, tokenizer, tests, options.batch_size))
    options.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = options.output.with_suffix(".safetensors")
    save_file(weights, checkpoint)
    report = {
        "model": "Full BERT trial" if options.full else "Partial BERT trial", "checkpoint": MODEL_REVISION,
        "seed": SEED, "device": str(model.device), "train_size": len(training),
        "train_toxic": pos, "validation_size": len(validation), "trainable_parameters": sum(p.numel() for p in params.values()),
        "learning_rate": options.learning_rate, "batch_size": options.batch_size, "train_max_tokens": options.train_max_tokens,
        "patience": options.patience, "history": history, "seconds": perf_counter() - started,
        "calibrator": {"intercept": float(calibrator.intercept_[0]), "coefficient": float(calibrator.coef_[0][0])},
        "metrics": binary_metrics([row["label"] for row in tests], test_scores, threshold),
    }
    options.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "local_runs" / "partial_trial.json")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-size", type=int, default=256)
    parser.add_argument("--validation-size", type=int, default=160)
    parser.add_argument("--train-max-tokens", type=int, default=128)
    args = parser.parse_args()
    run(args)
