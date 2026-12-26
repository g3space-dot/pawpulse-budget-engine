# PawPulse Budget Engine

**PetFinder.my - AI Fur Good (Kaggle Hackathon Submission Package)**  
Dual-track target: **Main Track ($20,000)** + **Budget Deployment Award ($5,000)** (plus **Community Engagement** anti-bot integrity synergy).

> Zero server hosting fees (`$0/mo`). Zero runtime ML API fees (`$0/mo`). Zero live PetFinder.my scraping. Zero custody of donor cash.

## Architecture

```text
Kaggle Starter CSVs (auto-detected at /kaggle/input/...)
  OR Schema-Faithful Synthetic Benchmark (offline fallback, explicitly stamped)
        |
        v
notebook/train_and_validate.py  (pure NumPy + SciPy; zero sklearn/LightGBM lock-in)
  |-- Model A: Adoption-Urgency Scorer (5-fold GroupKFold by RescuerID)
  |            Tabular GBDT + L2 Logistic + 70-term TF-IDF NLP + Nested OOF Platt
  |-- Model B: Photo Uplift Lab (12 Pawpularity binary flags, 5-fold stratified-binned)
  |            Main Ridge + Pairwise-Interaction Ridge + Compact GBDT
  |-- Model C: Anti-Bot Engagement Guard (12,000 overlapping synthetic session-windows)
  |            Velocity-trap baseline vs GBDT + L2 Logistic (human override gate)
        |
        v
web_app/models/pawpulse_weights.json  (< 200 KB compact JSON bundle)
        |
        v
Static Browser App (Cloudflare Pages / GitHub Pages Free Tier — $0/mo)
  |-- js/inference.js     (exact JS mirror of training math, < 1 ms/score)
  |-- pawpulse-embed.js   (drop-in non-custodial Care Boost listing badge)
  |-- index.html          (Shelter Queue, Live Scorer, Photo Lab, Anti-Bot, Economics)
```

## Directory Index

- `notebook/train_and_validate.py` — reproducible end-to-end training, CV, calibration, error analysis, and JSON exporter.
- `notebook/petfinder_pawpulse_pipeline.ipynb` — valid `nbformat v4` Kaggle Notebook wrapping the exact pipeline.
- `notebook/build_notebook.py` — regenerates the `.ipynb` directly from `train_and_validate.py`.
- `notebook/validation_report.json` — machine-readable CV metrics and provenance stamp from the latest run.
- `web_app/` — zero-build static web app + `_headers` for Cloudflare Pages + `pawpulse-embed.js`.
- `KAGGLE_WRITEUP_DRAFT.md` — Kaggle Writeup draft (strictly <= 1,500 words).
- `DEMO_VIDEO_SCRIPT_2M45S.md` — <= 3-minute walkthrough script, submission checklist, and Kaggle CSV rerun guide.
- `LICENSE` — MIT License (code).
- `LICENSE-DOCS` — CC BY 4.0 (written documentation).

## Quickstart (Local Verification)

```bash
# 1. Train & export browser weights (auto-detects Kaggle CSVs or falls back to synthetic)
python notebook/train_and_validate.py

# 2. Regenerate Kaggle Notebook
python notebook/build_notebook.py

# 3. Serve static web app locally
python -m http.server 8788 --directory web_app
# Open http://127.0.0.1:8788/
```

## Free Deployment

Deploy the `web_app/` directory directly to **Cloudflare Pages** or **GitHub Pages** (`$0/mo` static bandwidth, no environment variables, no backend, no API keys). `_headers` configures CSP, `nosniff`, `DENY`, and JSON caching automatically on Cloudflare Pages.

## Data Integrity & Compliance

- Never scrapes, crawls, or queries live `PetFinder.my`.
- Committed weights (`web_app/models/pawpulse_weights.json`, `49.8 KB`) and `notebook/validation_report.json` are trained directly on the official Kaggle starter CSVs (`KAGGLE_OFFICIAL_STARTER_CSV`: `14,993` adoption rows + `9,912` Pawpularity rows). Offline runs without mounted CSVs fall back cleanly to `SYNTHETIC_BENCHMARK_OFFLINE`.
- Payment checkouts, sponsor-match ledgers, and share-burst feeds in the demo UI are explicitly simulated sandbox hooks.
