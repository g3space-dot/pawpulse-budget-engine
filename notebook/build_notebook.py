#!/usr/bin/env python3
"""Generate a valid nbformat v4 Kaggle Notebook (`petfinder_pawpulse_pipeline.ipynb`)."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_DIR = Path(__file__).resolve().parent


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def main() -> None:
    train_src = (NOTEBOOK_DIR / "train_and_validate.py").read_text(encoding="utf-8")

    # Replace __file__-relative ROOT/NOTEBOOK_DIR with safe Kaggle/local working path
    kaggle_body = train_src.replace(
        "ROOT = Path(__file__).resolve().parent.parent\nNOTEBOOK_DIR = Path(__file__).resolve().parent",
        "NOTEBOOK_DIR = Path.cwd()\nROOT = NOTEBOOK_DIR.parent if (NOTEBOOK_DIR.parent / 'web_app').exists() else NOTEBOOK_DIR",
    )

    cells = [
        md_cell(
            "# PawPulse Budget Engine — Reproducible ML & Browser-Weight Export Pipeline\n\n"
            "**Competition:** PetFinder.my - AI Fur Good (Main Track + Budget Deployment Award)\n\n"
            "**What this notebook does:**\n"
            "1. **Auto-detects official PetFinder.my starter CSVs** under `/kaggle/input/...` (`petfinder-adoption-prediction` 14,993 rows and `petfinder-pawpularity-score` 9,912 rows).\n"
            "2. **Falls back cleanly** to a clearly stamped `SYNTHETIC_BENCHMARK_OFFLINE` generator when run outside Kaggle without mounted CSVs (synthetic numbers are never presented as official Kaggle CSV results).\n"
            "3. Trains and cross-validates three compact, zero-dependency pure-NumPy/SciPy models:\n"
            "   - **Model A — Adoption-Urgency & Sponsorship-Priority Scorer** (`5-fold GroupKFold by RescuerID` to prevent shelter-template leakage; Hybrid Tabular GBDT + L2 Logistic + 70-term TF-IDF Description Logistic, nested out-of-fold Platt calibrated + companion `AdoptionSpeed` Ridge regressor).\n"
            "   - **Model B — Photo Composition / Pawpularity Uplift Recommender** (`5-fold Stratified-Binned KFold` on 12 binary flags; Ridge vs Pairwise-Interaction Ridge vs GBDT blend, generating counterfactual 1–2 shot fixes with honest metadata-only RMSE caveats).\n"
            "   - **Model C — Engagement Integrity Anti-Bot Guard** (`SYNTHETIC_ENGAGEMENT_LOG`, 12,000 session-windows including hard-negative viral WhatsApp rescue appeals and slow evasive bots).\n"
            "4. Exports **`web_app/models/pawpulse_weights.json` (<200 KB)** so 100% of inference runs inside the user's browser on free static hosting (`$0/mo` hosting + `$0/mo` inference per 1,000 active users).\n\n"
            "**Zero live PetFinder.my scraping.** Code license: `MIT`. Docs license: `CC BY 4.0`."
        ),
        md_cell(
            "## 1. Environment Check & Data Source Detection\n\n"
            "Attach `petfinder-ai-fur-good` (or both historical competitions `petfinder-adoption-prediction` and `petfinder-pawpularity-score`) via Kaggle's **Add Input** sidebar before running **Save & Run All** to switch automatically from `SYNTHETIC_BENCHMARK_OFFLINE` to `KAGGLE_OFFICIAL_STARTER_CSV`."
        ),
        code_cell(
            "import sys, platform, numpy, scipy\n"
            "print('Python:', sys.version.split()[0], '| OS:', platform.system())\n"
            "print('NumPy:', numpy.__version__, '| SciPy:', scipy.__version__)"
        ),
        md_cell(
            "## 2. Core Pipeline (Training, GroupKFold Validation, Calibration, Error Analysis & JSON Export)"
        ),
        code_cell(kaggle_body),
        md_cell(
            "## 3. Run End-to-End Pipeline & Verify Exported Artifact"
        ),
        code_cell(
            "main()\n"
            "out_w = WEB_MODELS_DIR / 'pawpulse_weights.json'\n"
            "out_r = NOTEBOOK_DIR / 'validation_report.json'\n"
            "print('Weights bytes:', out_w.stat().st_size)\n"
            "print('Report bytes :', out_r.stat().st_size)\n"
            "assert out_w.stat().st_size < 200 * 1024, 'Weights exceeded 200 KB Budget target!'"
        ),
        md_cell(
            "## 4. Inspect Error Analysis Slices & Calibration Reliability Table"
        ),
        code_cell(
            "with open(NOTEBOOK_DIR / 'validation_report.json', 'r', encoding='utf-8') as f:\n"
            "    rep = json.load(f)\n"
            "print('DATA PROVENANCE:', rep['data_source'])\n"
            "print('\\n--- Model A Calibration Bins (Nested OOF Platt) ---')\n"
            "for b in rep['adoption']['calibration_bins']:\n"
            "    print(f\"{b['bin']:>8s} | n={b['count']:5d} | pred={b['mean_pred']:.3f} | actual={b['empirical_rate']:.3f}\")\n"
            "print('\\n--- Model A Error Slices ---')\n"
            "for s in rep['adoption']['error_slices']:\n"
            "    print(f\"{s['slice']:<24s} | n={s['n']:5d} | act={s['actual_rate']} | pred={s['pred_mean']} | brier={s['brier']} | auc={s.get('auc')}\")\n"
            "print('\\n--- Model B Residual Quantiles (Pawpularity points) ---')\n"
            "print(rep['pawpularity']['abs_error_quantiles'])\n"
            "print('Note:', rep['pawpularity']['note'])"
        ),
        md_cell(
            "## 5. Parity Spot-Check (Confirm Fresh Profile Scoring Matches Browser `inference.js`)\n\n"
            "Prints one reference feature vector and predicted score so judges can paste the exact same pet into the live web app's **Live Pet Scorer** and confirm numerical parity."
        ),
        code_cell(
            "with open(WEB_MODELS_DIR / 'pawpulse_weights.json', 'r', encoding='utf-8') as f:\n"
            "    bundle = json.load(f)\n"
            "sample_pet = {\n"
            "    'Type': 1, 'Name': 'Kopi', 'Age': 48, 'Breed1': 307, 'Breed2': 0,\n"
            "    'Gender': 1, 'Color1': 1, 'Color2': 0, 'Color3': 0,\n"
            "    'MaturitySize': 3, 'FurLength': 1, 'Vaccinated': 2, 'Dewormed': 1,\n"
            "    'Sterilized': 2, 'Health': 2, 'Quantity': 1, 'Fee': 50, 'State': 41326,\n"
            "    'VideoAmt': 0, 'PhotoAmt': 1,\n"
            "    'Description': 'Quiet senior mixed dog recovering from leg injury, needs patient home.'\n"
            "}\n"
            "def eval_tree(node, x):\n"
            "    while 'v' not in node:\n"
            "        node = node['l'] if x[node['f']] <= node['t'] else node['r']\n"
            "    return node['v']\n"
            "x_raw = build_adoption_features([sample_pet])[0]\n"
            "ma = bundle['model_a_adoption']\n"
            "xs = (x_raw - np.array(ma['scaler']['mean'])) / np.array(ma['scaler']['scale'])\n"
            "z_lr = float(np.dot(xs, ma['logistic']['coef']) + ma['logistic']['intercept'])\n"
            "z_gb = ma['gbdt']['base_score'] + sum(eval_tree(t, x_raw) for t in ma['gbdt']['trees'])\n"
            "nlp_m = ma['nlp_tfidf']\n"
            "idx_m = {w: i for i, w in enumerate(nlp_m['vocab'])}\n"
            "vec = np.zeros(len(nlp_m['vocab']))\n"
            "counts = {}\n"
            "for tok in tokenize(sample_pet['Description']):\n"
            "    if tok in idx_m: counts[idx_m[tok]] = counts.get(idx_m[tok], 0) + 1\n"
            "for j, c in counts.items(): vec[j] = (1.0 + math.log(c)) * nlp_m['idf'][j]\n"
            "if np.linalg.norm(vec) > 1e-9: vec /= np.linalg.norm(vec)\n"
            "z_nlp = float(np.dot(vec, nlp_m['coef']) + nlp_m['intercept'])\n"
            "bw = ma['blend_weights']\n"
            "z_blend = bw['gbdt']*z_gb + bw['logistic']*z_lr + bw['nlp']*z_nlp\n"
            "p_cal = float(sigmoid(np.array([z_blend * ma['platt']['coef'][0] + ma['platt']['intercept']]))[0])\n"
            "print(f'Sample Pet (Kopi) -> z_gb={z_gb:.4f}, z_lr={z_lr:.4f}, z_nlp={z_nlp:.4f}, P(Speed==4)={p_cal:.4f}')"
        ),
        md_cell(
            "## 6. Deployment Handoff\n\n"
            "1. Download `web_app/models/pawpulse_weights.json` from Kaggle Notebook Output.\n"
            "2. Replace `web_app/models/pawpulse_weights.json` in the static site repo.\n"
            "3. Push to Cloudflare Pages or GitHub Pages (`$0/mo` static hosting, zero runtime API keys).\n"
            "4. Update `KAGGLE_WRITEUP_DRAFT.md` with the official `KAGGLE_OFFICIAL_STARTER_CSV` validation metrics before submitting."
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
                "mimetype": "text/x-python",
                "file_extension": ".py",
            },
        },
        "cells": cells,
    }

    out = NOTEBOOK_DIR / "petfinder_pawpulse_pipeline.ipynb"
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote valid nbformat v4 notebook: {out} ({out.stat().st_size} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
