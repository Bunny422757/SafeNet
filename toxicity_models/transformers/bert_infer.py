"""Run the pinned TextDetox multilingual BERT checkpoint for SafeNet."""
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock
import unicodedata

MODEL_NAME = "textdetox/bert-multilingual-toxicity-classifier"
MODEL_REVISION = "8fe5526e9c6b69cf1a615104a2ad037fb266c670"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".huggingface"
MAX_TOKENS = 512
WINDOW_OVERLAP = 96
# This checkpoint documents class index 1 as toxic.
TOXIC_INDEX = 1
_load_lock = Lock()


def normalize_comment(text: str) -> str:
    """Normalize Unicode and whitespace while preserving case, emoji and punctuation."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


@lru_cache(maxsize=2)
def _load_model(device: int):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from comments.ssl_certificates import configure_tls_trust

    configure_tls_trust()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    options = {"revision": MODEL_REVISION, "cache_dir": str(CACHE_DIR)}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, use_safetensors=True, **options
    )
    if model.config.num_labels != 2:
        raise ValueError("The BERT toxicity checkpoint must provide two classes.")
    model.to("cpu" if device == -1 else f"cuda:{device}")
    model.eval()
    return tokenizer, model


def iter_comment_features(texts, device=-1, batch_size=8):
    """Yield window owners, toxicity scores, mean token embeddings, and window text in batches."""
    if batch_size < 1:
        raise ValueError("BERT batch size must be positive.")
    if not texts:
        return

    import torch

    with _load_lock:
        tokenizer, model = _load_model(device)

    for block in range(0, len(texts), batch_size * 4):
        last = min(block + batch_size * 4, len(texts))
        # Similar-sized inputs use less padded attention. Owner IDs restore caller order.
        indices = sorted(range(block, last), key=lambda index: len(texts[index]))
        yield from _score_block(texts, indices, tokenizer, model, torch, batch_size)


def _score_block(texts, indices, tokenizer, model, torch, batch_size):
    for first in range(0, len(indices), batch_size):
        current = indices[first:first + batch_size]
        normalized = [normalize_comment(texts[index]) for index in current]
        encoded = tokenizer(
            normalized,
            truncation=True,
            max_length=MAX_TOKENS,
            stride=WINDOW_OVERLAP,
            return_overflowing_tokens=True,
            return_special_tokens_mask=True,
            return_offsets_mapping=True,
        )
        owners = encoded.pop("overflow_to_sample_mapping")
        offsets = encoded.pop("offset_mapping")
        window_texts = []
        for owner, spans in zip(owners, offsets):
            real_spans = [(start, stop) for start, stop in spans if stop > start]
            window_texts.append(normalized[owner][real_spans[0][0]:real_spans[-1][1]] if real_spans else "")
        for start in range(0, len(owners), batch_size):
            stop = start + batch_size
            inputs = tokenizer.pad(
                {key: values[start:stop] for key, values in encoded.items()},
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                special_tokens = inputs.pop("special_tokens_mask")
                output = model.bert(**inputs)
                logits = model.classifier(model.dropout(output.pooler_output))
                scores = logits.softmax(dim=-1)[:, TOXIC_INDEX]
                mask = inputs.attention_mask * (1 - special_tokens)
                weights = mask.unsqueeze(-1)
                embeddings = (output.last_hidden_state * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
            yield (
                [current[owner] for owner in owners[start:stop]],
                scores.cpu().numpy(),
                embeddings.cpu().numpy(),
                window_texts[start:stop],
            )


def predict_label1_prob(texts: list[str] | str, device: int = -1, batch_size: int = 8) -> list[float]:
    """Return the highest toxicity probability across each comment's windows."""
    if isinstance(texts, str):
        texts = [texts]
    scores = [0.0] * len(texts)
    for owners, probabilities, _, _ in iter_comment_features(texts, device, batch_size):
        for owner, probability in zip(owners, probabilities):
            scores[owner] = max(scores[owner], float(probability))
    return scores
