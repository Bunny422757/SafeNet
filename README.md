# SafeNet

**[Launch SafeNet](https://safenet.tail4a8f64.ts.net/)** (live Django application) | [Try the static demo](https://bunny422757.github.io/SafeNet/) (simulated workflow)

The live app runs the original Django moderation workflow and uses the genuine BERT model and adapted checkpoint to score synchronized comments.

- **Availability.** The live app runs on a laptop through Tailscale Funnel. It is available while the laptop is awake, online, and running SafeNet. The static demo remains available separately.
- **Google access.** Users connect a channel they manage with read-only YouTube OAuth. If the YouTube project is in External Testing, only listed test users can consent and refresh tokens expire after seven days. Wider access is subject to [Google OAuth verification](https://support.google.com/cloud/answer/13463073). [Google audience and testing restrictions](https://support.google.com/cloud/answer/15549945).
- **Comment sync and quota.** The hosted service syncs published comments on public videos owned by the connected channel. YouTube removals are disabled on the hosted instance. All hosted users share the project's YouTube Data API quota. The default allocation for these read endpoints is 10,000 units per day, with one unit per list request or additional page and a reset at midnight Pacific Time. The project's actual allocation is shown in Google Cloud. [YouTube Data API quota costs](https://developers.google.com/youtube/data/determine_quota_cost).

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![Django 5.2 LTS](https://img.shields.io/badge/Django-5.2_LTS-092E20)
![License MIT](https://img.shields.io/badge/License-MIT-2448D6)

SafeNet helps YouTube creators review large comment queues without handing moderation decisions entirely to a model. The local Django application synchronizes top-level comments, scores them with multilingual BERT, and gives reviewers a queue that shows model scores, disagreement, and moderation history.

The separate browser demo uses fictional comments and preset predictions to demonstrate search, filters, pagination, and human correction. It runs entirely in the browser with no YouTube connection. See [local demo and release instructions](docs/release.md).

![SafeNet moderation queue showing sample comments and reviewer controls](docs/screenshots/moderation.png)

*Captured from the running application with a disposable demo database. The comments, scores, and activity in this screenshot are examples.*

## Features

- Connect a YouTube channel through Google OAuth and synchronize uploads and top-level comments.
- Review comments by text, language, category, confidence, or moderation status. Inspect BERT scores and model disagreement in a split-pane dashboard.
- Mark comments neutral, save a toxicity correction, or explicitly confirm removal. Keep a record of moderator actions and the original prediction.
- Reclassify edited comments and retry failed predictions on later syncs.
- Explore saved benchmark comparisons, calibration, and latency in the Model Performance view.

## Architecture

```mermaid
flowchart LR
    Moderator --> UI[SafeNet dashboard]
    UI --> Django[Django views and access controls]
    Django --> Sync[Comment synchronization]
    Sync --> YT[YouTube Data API]
    Sync --> Model[TextDetox BERT and optional local classifier]
    Model --> Policy[Review and moderation policy]
    Policy --> Store[(SQLite comments and audit records)]
    Django --> Store
    Store --> Feedback[Reviewed labels and candidate retraining]
```

SafeNet uses Python, Django, SQLite, Bootstrap, PyTorch, Hugging Face Transformers, scikit-learn, and the YouTube Data API. The model handles long comments in overlapping windows. The local category model provides suggestions. Automatic removal is disabled by default and also requires independently validated model evidence.

## Training and moderation workflow

```mermaid
flowchart LR
    Dataset[Licensed benchmark data] --> Train[Train candidate on public training split]
    Train --> Calibrate[Select and calibrate on validation split]
    Calibrate --> Test[Evaluate on held-out test split]
    Test --> Compare[Compare recall, false positives and language slices]
    Compare --> Report[Save offline benchmark report]
    Source[YouTube comment] --> Windows[Normalize and split into overlapping windows]
    Windows --> Scores[Score with BERT and an optional adapted head]
    Scores --> Gate[Check confidence, disagreement and safety eligibility]
    Gate --> Review[Human review when evidence is uncertain]
    Review --> Audit[Store original evidence and corrected label]
```

SafeNet records corrections separately from original predictions. Native Telugu comments are sent to human review. An explicit configuration setting and independently validated model policy are both required to authorize automatic removal. The measured policy currently authorizes zero automatic removals.

## Run locally

The dependency versions were verified on Windows x64 with Python 3.13. Run these commands from the project directory in PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip==26.3.1 setuptools==84.2.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe manage.py migrate
.\.venv\Scripts\python.exe manage.py createsuperuser
.\.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

Open [SafeNet](http://127.0.0.1:8000/). You can sign in and view the included benchmark reports before connecting a channel.

To synchronize comments, enable **YouTube Data API v3** in Google Cloud, create an OAuth **Web application** client, and register `http://127.0.0.1:8000/oauth/callback/` as an authorized redirect URI. If you use `localhost`, register that exact host as well. Fill in `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` in your local `.env`, then use **Channel → Authorize with Google / YouTube**. Keep the local `.env`, OAuth files, and database private.

## Model evaluation

![SafeNet Model Performance page displaying the saved independent benchmark](docs/screenshots/models.png)

*Captured from the running Model Performance page. The values come from the saved evaluation report.*

| Model | English accuracy | Macro F1 | Toxic recall |
|---|---:|---:|---:|
| Original BERT | 85.8% | 0.674 | 65.2% |
| Adapted BERT | **85.9%** | **0.676** | **65.2%** |
| Frozen-feature trial | 91.4% | 0.725 | 51.5% |
| Partial fine-tuning trial | 92.0% | 0.665 | 28.8% |

These figures come from **800 held-out English Civil Comments**, a news-comment benchmark. Production accuracy and live moderation precision are unmeasured. The saved evaluation also reports a separate 326-example Telugu hate-speech proxy and a 26-example contrastive check. The trial models stayed experimental because they missed more toxic comments despite higher English accuracy. The frozen-feature trial also regressed on several multilingual checks. The adapted BERT checkpoint remains the evaluated serving model. Fresh checkouts use the upstream BERT fallback until a trusted local adapted checkpoint is installed.

The offline moderation policy got 633 of 704 direct decisions right (**89.9%**) and routed 96 of 800 comments to review. In three alternating warm runs on a four-thread Windows CPU, the same 32-comment batch went from **8.29 s to 4.47 s** after sorting inputs by length to reduce padding. Maximum probability drift was below 0.000001. Native Telugu script remains routed to human review. See the [independent evaluation](toxicity_models/benchmark/independent_results.json) and [engineering report](ENGINEERING_REPORT.md).

## Models and data

The [third-party notices](THIRD_PARTY_NOTICES.md) describe the source licenses and which files stay local. SafeNet fetches the pinned TextDetox model from Hugging Face on first use. Its approximately 711 MB weights are cached in `.huggingface/`. Set `HF_HUB_OFFLINE=1` after the first download if you need offline inference.

A fresh checkout uses the BERT-only fallback. The optional adapted head, category artifacts, and original local training CSV are private or lack verified redistribution rights. They are omitted from this source snapshot. If you already have trusted copies, keep them at their original paths:

- `toxicity_models/models/bert_domain_head.joblib` for the adapted head.
- `toxicity_models/models/` for the optional category bundle and its metrics.
- `toxicity_models/cleaned_shuffled_dataset.csv` for the original authorized training examples.

To train a new local domain head, use an authorized CSV with `Context_or_Example_Sentence` and `Category_of_Toxicity` columns. The trainer writes a trial artifact. Review its performance before activating it locally. Exact reproduction of the historical adapted head requires the original examples.

```powershell
.\.venv\Scripts\python.exe -m toxicity_models.domain_head --dataset PATH_TO_AUTHORIZED_CSV
.\.venv\Scripts\python.exe -m toxicity_models.benchmark.prepare_data
.\.venv\Scripts\python.exe -m toxicity_models.benchmark.experiment --report toxicity_models/benchmark/local_runs/evaluation.json --rows toxicity_models/benchmark/local_runs/predictions.csv
.\.venv\Scripts\python.exe manage.py retrain_model
```

The public benchmark preparation command downloads from licensed sources. The experiment compares public candidates and the original BERT model, plus the adapted head when installed. Reports can differ from the historical run without the original CSV used for duplicate exclusion. The category retraining command stages local candidates using reviewed feedback.

## Security and privacy

- Keep OAuth files, the SQLite database, local feedback, and model checkpoints private. The public repository includes aggregate benchmark reports and demo fixtures.
- Browser moderation requires authorization. Creator scope and CSRF checks protect application actions. A confirmed action records the result in the audit log.
- The Pages demo has no backend, OAuth, analytics, or live moderation. Corrections are stored in memory and reset when the page reloads.

## Repository structure

| Path | Purpose |
|---|---|
| `SafeNet/`, `comments/` | Django configuration, application code, templates, migrations, and tests |
| `toxicity_models/` | Inference, training scripts, and saved evaluation reports |
| `demo/`, `scripts/` | Static demo, build, validation, and release audit |
| `docs/`, `.github/workflows/` | Screenshots, release instructions, CI, and Pages deployment |

## Limitations and future work

- Synchronization covers top-level comments. Replies and continuous scheduling are outside the current scope.
- Multilingual data is limited. Romanized or mixed-language comments can be misclassified, and model scores should inform human review.
- Moderation writes require YouTube authorization. The development server is intended for local use.
- More representative multilingual YouTube examples, better cross-language calibration, and hardware-specific latency measurements would help evaluate future policy changes.

## Tests

```powershell
.\.venv\Scripts\python.exe manage.py check
.\.venv\Scripts\python.exe manage.py makemigrations --check --dry-run
.\.venv\Scripts\python.exe manage.py test --noinput
```

The release test suite contains 98 Django tests. Tests use isolated Django databases and mock YouTube operations. The Django application source uses the original [MIT license](LICENSE). External models and datasets retain their published terms.
