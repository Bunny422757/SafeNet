# SafeNet engineering report

SafeNet is a local Django application for reviewing YouTube comments. Its purpose is to surface potentially harmful comments while giving moderators control over uncertain and destructive decisions. The stack is Django, SQLite, Bootstrap, PyTorch, Transformers, and scikit-learn. The application uses YouTube OAuth and binds to loopback for local development.

## Audit and baseline

The existing 26-comment contrastive benchmark was too small to support production claims. Its binary scores were 14/26 for original BERT and 18/26 for the adapted head, with 11 of 16 direct decisions correct. The existing 1,024-example training set was imbalanced, contained templated examples, and lacked native Telugu script. The original agreement threshold used uncalibrated scores and had no independent evidence requirement. The TF-IDF category model also had a small feedback set. A random feedback split could expose duplicate text across training and evaluation.

The Django audit found variable-length padding overhead, duplicated remote removal paths, incomplete pagination safeguards, stale feedback after edits, no structured score or synchronization fields, and unescaped DOM interpolation on the performance page. Some external errors were exposed verbatim and video creation validated a URL too late. OAuth refresh failures could invalidate a channel even on a transient outage. Existing user changes, active checkpoints, and the original 86 tests were preserved.

## Architecture and request flow

```mermaid
flowchart LR
    Y[YouTube OAuth and paginated reads] --> S[Django sync service]
    S --> D[(SQLite comments and sync state)]
    S --> B[Cached BERT and adapted head]
    B --> P[Language and confidence policy]
    P --> D
    D --> U[Creator dashboard and moderation queue]
    U --> A[Authorized moderator action]
    A --> F[(Original evidence and corrected label)]
    A --> D
    F --> C[Offline category candidate]
    X[Public train and validation splits] --> T[Offline candidate training]
    T --> E[Independent test report]
    E --> U
```

Sync retrieves top-level pages with bounded transient-read retries, rejects cyclic tokens, and skips duplicate comment IDs. An incomplete or malformed listing cannot decide that unseen comments were deleted. Edited text resets model evidence, and failed predictions enter review and are retried on later syncs. Model decisions use optimistic state checks when persisting. The indexed video/date, video/status, and action-history query paths support pagination and audit lookups. The brief database transaction that claims a removal is separate from the remote call. The audit row records the eventual outcome and prevents a concurrent request from starting a second removal.

The classifier normalizes Unicode and whitespace while preserving punctuation, case, Telugu characters, and emoji. It scores overlapping 512-token windows. The domain head combines character and word TF-IDF, frozen BERT embeddings, and the upstream toxicity score. The feedback model only suggests a toxicity category. It cannot escalate a decision or authorize removal. The dashboard marks disagreement explicitly and sends native or mixed Telugu script to review. Latin script alone is recorded as unconfirmed until a moderator supplies a language.

Automatic moderation is off by default. An active head also needs independent evidence at the identical configured same-window agreement score. The evidence must meet the lower bound of 95% precision under a two-sided 95% Wilson interval and the minimum eligible support. The serving head has no qualifying evidence. Human review remains available. Direct YouTube removal requires an authorized moderator. Third-party rejection has no hard-delete fallback.

## Dataset provenance

| Dataset | Train | Validation | Test | Usage |
| --- | ---: | ---: | ---: | --- |
| Jigsaw Civil Comments, CC0 | 1,594 | 499 | 800 | Broad English toxicity |
| IIIT Hyderabad Telugu-Hatespeech, CC BY 4.0 | — | — | 326 | Separate native-script hate-speech proxy |
| SafeNet contrastive checks | — | — | 26 | Diagnostic pairs across writing styles |
| Existing SafeNet domain head | 1,024 | — | — | Existing serving head |

Civil Comments splits contain 148, 45, and 66 positive labels. Its binary label uses the published crowd annotation fraction at 0.5. Seed 437 selects blocks from each official split and retains their natural class distribution. Deduplication reserves the existing development texts and contrastive checks, rejects exact-label conflicts, and uses character 3–5-gram cosine similarity for near duplicates. Split precedence is test, validation, then train. The Telugu test sample includes all 76 positive cases and 250 randomly sampled negatives. Its negative label means absence of annotated hate speech. It cannot establish overall toxicity or estimate production prevalence. Public downloads keep text in ignored local files. JSON and CSV reports expose dataset row IDs and metrics without raw comments. [Civil Comments source and license](https://www.tensorflow.org/datasets/catalog/civil_comments) · [Telugu corpus and license](https://huggingface.co/datasets/mounikaiiith/Telugu-Hatespeech)

HOLD-Telugu is a more relevant YouTube code-mixed dataset. The study documents manual annotation, but a reusable, appropriately licensed split was not verified in this implementation. DravidianCodeMix is relevant methodology for other Dravidian languages. Neither was silently remapped to general Telugu toxicity labels. [HOLD-Telugu study](https://aclanthology.org/2024.dravidianlangtech-1.8/) · [DravidianCodeMix study](https://arxiv.org/abs/2106.09460)

## Training and model card

The active checkpoint is TextDetox multilingual BERT revision `8fe5526e9c6b69cf1a615104a2ad037fb266c670` with SafeNet’s existing domain head. It is intended for triage of comment text on local CPU infrastructure. Scores represent model evidence. The English validation calibrators are experimental and lack multilingual validation. [Upstream model card](https://huggingface.co/textdetox/bert-multilingual-toxicity-classifier)

Two Civil Comments candidates search three L2 strengths and weighted versus unweighted fitting. A validation-only sweep selects binary thresholds. Platt calibration uses validation examples and final metrics use the official test sample. The partial BERT trial updates the final encoder layer and classification layer on 256 examples. It uses AdamW, class-weighted loss, gradient clipping, and a validation ROC-AUC checkpoint with patience-based early stopping. Two CPU epochs ran. A GPU was unavailable for the full-training trial. The runner accepts an explicit CUDA device for full fine-tuning. MuRIL has relevant Indic and transliteration coverage. Multilingual MiniLM is a smaller alternate encoder. Neither was benchmarked or promoted. [MuRIL model card](https://huggingface.co/google/muril-base-cased) · [Multilingual MiniLM model card](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384)

| Model | English test accuracy | Macro F1 | False positive rate | False negative rate |
| --- | ---: | ---: | ---: | ---: |
| Original BERT | 85.8% | 0.674 | 12.4% | 34.8% |
| Current adapted BERT | 85.9% | 0.676 | 12.3% | 34.8% |
| Civil Comments lexical | 87.5% | 0.645 | 8.4% | 57.6% |
| Civil Comments frozen BERT | 91.4% | 0.725 | 5.0% | 48.5% |
| Partial BERT | 92.0% | 0.665 | 2.3% | 71.2% |

The English candidate scores improved accuracy on a heavily negative test set and traded away toxic recall. The frozen candidate also dropped contrastive English accuracy from 9/12 to 7/12, romanized Telugu from 5/6 to 4/6, and mixed-language accuracy from 3/4 to 2/4. Native-script contrastive accuracy was 1/4 for the active head and 2/4 for the trial. The 326-row Telugu proxy exposed near-zero hate-speech recall, including a 93.4% false-negative rate for the active head. SafeNet keeps the current head and native-script human-review fallback. The active head’s contrastive errors included benign joke references, colloquial praise, affectionate comments, gaming slang, and missed native-script and code-mixed attacks.

The current policy sent 96 of 800 English rows to review (12.0%) and got 633 of 704 direct decisions right (89.9%). The previous same-window eligibility rule selected six comments, including two false positives. The validation-gated serving policy authorizes zero of 800 for automatic removal. The English-only calibration trial produced 96.3% direct accuracy at 85.5% direct coverage, with 25 false allows and no threshold that qualified for automatic removal. It stays a trial. Production accuracy and live-action precision are unmeasured.

See [the independent JSON report](toxicity_models/benchmark/independent_results.json), the locally generated prediction CSV, and [partial-training report](toxicity_models/benchmark/partial_trial.json) for per-class precision/recall/F1, confusion counts, ROC-AUC and PR-AUC, reliability bins, report settings, sources, and training details.

## Runtime and application verification

A four-thread Windows CPU comparison used the same cached checkpoint, inputs and process with three alternating warm runs. Single-comment median moved from 483 ms to 448 ms. The 32-comment median moved from 8.29 s to 4.47 s. The largest absolute score change was 0.0000000634. Sorting small input blocks by length reduced padded attention, and embeddings now use a batched token mask. Duplicate texts are inferred once per batch. Timing is local and other validation processes were active. Running the benchmark separately with six threads measures an additional cold first request, warm inference, and throughput. [Runtime report](toxicity_models/benchmark/runtime_comparison.json)

All 97 Django tests passed, including the original 86 tests. Django reports no unapplied migrations or system-check errors. The updated application started at loopback in 1.16 s from process launch to successful sign-in HTTP response. Authenticated HTTP checks with disposable records verified dashboard filtering, page 2, neutral-tab rendering, and the independent metrics with confusion counts. Observed response times were 374 ms, 254 ms, 227 ms, and 108 ms respectively. Browser accessibility capture failed after retry, so visual, modal-interaction, and mobile browser verification remain incomplete. Live YouTube moderation was not used for verification. Comparative dashboard query counts, stable memory and CPU profiles, and live API/sync throughput are unmeasured.

## Feedback, security, and operating limits

Authorized moderators can mark neutral, save a toxic correction, or explicitly confirm YouTube removal. Corrections store label and original prediction separately with a text hash, score, category, and disagreement evidence. Edits invalidate feedback for training/export until the new text is reviewed. The local export excludes authors and comment IDs but still contains comment text. Keep it private. Web retraining stages a local candidate from current verified labels. It cannot replace the active category model. Category rollback uses validated previous local artifacts. Model artifacts are trusted local files.

Existing CSRF, OAuth, and creator scoping remain in use. Added controls check YouTube ownership for new creator registrations, validate URLs before persistence, restrict HTML insertion to text APIs, hide credentials in the admin form, keep transient refresh failures from unlinking a channel, and persist non-duplicated removal attempts. OAuth tokens remain in the local database, so restrict access to it and to its backups. A worker interruption during an external removal can leave a pending audit row. Verify remote status before resolving that row. Core classification uses no paid service. Real-time background scheduling, production telemetry, credential encryption at rest, a full navigation/sidebar redesign, and a labeled multilingual YouTube test corpus remain future work. Quantization and ONNX were not benchmarked. Replies are outside current synchronization scope.

## Local commands

Run from the project root with PowerShell.

```powershell
py -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe manage.py migrate
.\venv\Scripts\python.exe manage.py createsuperuser
.\venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

Configure Django and YouTube OAuth through `.env` using `.env.example` as the reference. Keep `AI_GUARDIAN_AUTO_MODERATE_TOXIC=False` for a review-only environment. `SAFENET_AUTOMATIC_SCORE` accepts 0.97–1 and the active artifact must independently qualify at that score. Sign in to view the dashboard, connect a channel, and fetch comments. Model weights are cached in `.huggingface`. Set `HF_HUB_OFFLINE=1` after download for offline model work.

```powershell
.\venv\Scripts\python.exe -m toxicity_models.benchmark.prepare_data
.\venv\Scripts\python.exe -m toxicity_models.benchmark.experiment
.\venv\Scripts\python.exe -m toxicity_models.benchmark.finetune --epochs 2 --threads 4
.\venv\Scripts\python.exe -m toxicity_models.benchmark.evaluate
.\venv\Scripts\python.exe -m toxicity_models.domain_head
.\venv\Scripts\python.exe manage.py retrain_model
.\venv\Scripts\python.exe manage.py export_feedback .\reviewed-feedback.jsonl
.\venv\Scripts\python.exe manage.py restore_category_model
.\venv\Scripts\python.exe manage.py test --noinput
```

## Change inventory

- Data, evaluation, and training work lives in `toxicity_models/benchmark/prepare_data.py`, `metrics.py`, `experiment.py`, and `finetune.py`. Generated reports include `independent_results.json`, `independent_predictions.csv`, `partial_trial.json`, and `runtime_comparison.json`.
- Inference and feedback training changed in `toxicity_models/transformers/bert_infer.py`, `toxicity_models/domain_head.py`, and `toxicity_models/retrain_model.py`.
- The Django backend changes are in `comments/models.py`, `forms.py`, `moderation.py`, `services.py`, `views.py`, `youtube_service.py`, `admin.py`, and migrations `0007_moderation_evidence` and `0008_toxic_feedback_audit`. The local commands cover feedback export, category staging and restore, and sync behavior.
- The dashboard and model-performance templates, comment cards, stylesheet, and moderation JavaScript implement the UI changes. `comments/test_advanced.py` adds regression coverage. `SafeNet/settings.py`, `.env.example`, `.gitignore`, and the README document local behavior.
