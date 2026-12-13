# Demo and release instructions

## Run the interactive demo

From the release directory, run:

```powershell
py -3.13 scripts/build_demo.py
py -3.13 -m http.server 8770 --bind 127.0.0.1 --directory build
```

Open `http://127.0.0.1:8770/SafeNet/`. The build creates a self-contained site. Its sample comments and scores are fictional. Model comparison values come from the saved evaluation reports. Demo changes live in browser memory and disappear on reload.

ONNX Runtime Web supports browser inference, but the pinned TextDetox weights alone are about 711 MB and the adapted pipeline also needs the tokenizer, local TF-IDF model, and domain-head feature transforms and moderation rules. A browser export would require redistribution review, likely quantization, and a prediction-parity benchmark on low-memory devices. The static demo uses preset values and shows that limitation in the interface. [Upstream checkpoint](https://huggingface.co/textdetox/bert-multilingual-toxicity-classifier/tree/8fe5526e9c6b69cf1a615104a2ad037fb266c670) · [ONNX Runtime Web and large models](https://onnxruntime.ai/docs/tutorials/web/large-models.html)

## First release

Complete OAuth grant revocation and client-secret rotation first. Work from the clean release directory in a fresh Git repository. Check the destination still has no branches and review any existing history before publication.

```powershell
git init -b main
git remote add origin https://github.com/Bunny422757/SafeNet.git
git add --all
git diff --cached --name-status
git diff --cached --check
py -3.13 scripts/audit_release.py --staged
gitleaks git --staged --redact=100 --no-banner .
git commit -m "Initial release of SafeNet AI moderation platform"
git push -u origin main
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Inspect the staged list and review both reports before committing. Treat a scanning or push-protection warning as a release blocker. Use an authenticated GitHub credential helper when Git requests login. Keep credentials out of the remote URL and history.

## GitHub Pages

In **Settings → Pages → Build and deployment → Source**, select **GitHub Actions**. After **Validate SafeNet** passes on `main`, **Publish interactive demo** triggers automatically. If Pages was configured after the first CI run, use **Actions → Publish interactive demo → Run workflow → main**.

Once the deployment succeeds, verify `https://bunny422757.github.io/SafeNet/` and its controls at desktop and mobile widths. Then add the live link near the start of the README and use the repository’s **About → Website** setting to point to it. [GitHub Pages configuration](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

Future updates should start from a clone of the published repository. Run the Django tests and demo checks, stage only reviewed changes, and scan the staged files again before a normal push.
