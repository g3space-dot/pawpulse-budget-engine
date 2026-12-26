#!/usr/bin/env python3
"""
PawPulse Budget Engine — End-to-End Training, Validation & JSON Weight Exporter
==============================================================================
PetFinder.my - AI Fur Good (Kaggle Hackathon, Dual-Track: Main + Budget Deployment)

Key design choices:
1. Auto-detects official PetFinder.my Kaggle starter CSVs when mounted at
   /kaggle/input/... (or via env PETFINDER_DATA_DIR).
2. Falls back cleanly to a clearly labeled SCHEMA-FAITHFUL SYNTHETIC BENCHMARK
   for offline local verification. Synthetic metrics are ALWAYS stamped
   `SYNTHETIC_BENCHMARK_OFFLINE` and must NEVER be presented as real Kaggle scores.
3. Zero external ML dependencies required (pure NumPy + SciPy): runs identically
   on local Python and on Kaggle notebooks, producing compact JSON weights
   (<200 KB) for 100% browser client-side inference ($0/mo inference & hosting).
4. Strictly read-only with respect to external sites — NEVER scrapes or queries
   live PetFinder.my.

License: MIT (code). Documentation: CC BY 4.0.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = Path(__file__).resolve().parent
WEB_MODELS_DIR = ROOT / "web_app" / "models"
WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

PAWPULARITY_FLAGS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

ADOPTION_TABULAR_COLS = [
    "Type",            # 1=Dog, 2=Cat
    "Age",             # months
    "Breed1",
    "Breed2",
    "Gender",          # 1=Male, 2=Female, 3=Mixed
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",    # 0=NS, 1=S, 2=M, 3=L, 4=XL
    "FurLength",       # 0=NS, 1=Short, 2=Medium, 3=Long
    "Vaccinated",      # 1=Yes, 2=No, 3=Not Sure
    "Dewormed",        # 1=Yes, 2=No, 3=Not Sure
    "Sterilized",      # 1=Yes, 2=No, 3=Not Sure
    "Health",          # 0=NS, 1=Healthy, 2=Minor Injury, 3=Serious Injury
    "Quantity",
    "Fee",             # MYR
    "State",
    "VideoAmt",
    "PhotoAmt",
]

ENGINEERED_ADOPTION_FEATURES = [
    "is_cat",
    "age_log",
    "is_baby_le_3m",
    "is_senior_ge_60m",
    "is_mixed_breed",
    "gender_female",
    "gender_mixed",
    "color_count",
    "maturity_size",
    "fur_length",
    "vaccinated_yes",
    "vaccinated_no",
    "dewormed_yes",
    "sterilized_yes",
    "sterilized_no",
    "health_injured",
    "health_serious",
    "medical_gap_score",
    "qty_log",
    "fee_is_zero",
    "fee_log",
    "video_any",
    "photo_log",
    "has_name",
    "desc_len_log",
    "desc_is_short",
    "urgent_vet_interaction",
    "photo_x_age",
]

BOT_FEATURE_NAMES = [
    "events_per_min",
    "inter_arrival_cv",
    "inter_arrival_entropy",
    "unique_referrer_ratio",
    "ua_entropy",
    "dwell_time_median_s",
    "zero_scroll_ratio",
    "repeat_subnet_ratio",
    "night_burst_fraction",
    "verified_donor_overlap",
]

# Verified subset of PetFinder.my schema terms & neutral rescue vocabulary
TOKEN_RE = re.compile(r"[a-z]{3,}")
STOP_WORDS = {
    "the", "and", "for", "with", "this", "that", "from", "are", "was", "were",
    "has", "have", "had", "but", "not", "you", "your", "her", "his", "she",
    "him", "our", "all", "can", "will", "just", "very", "also", "been", "being",
    "they", "them", "their", "out", "into", "more", "some", "who", "what", "when",
    "where", "please", "thank", "thanks", "pet", "pets", "animal", "animals",
}


# ---------------------------------------------------------------------------
# Metrics & Utilities (pure NumPy)
# ---------------------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = np.sum(y == 1)
    neg = np.sum(y == 0)
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    n = len(s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = np.sum(ranks[y == 1])
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    pos = int(np.sum(y == 1))
    if pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    precision = tp / ranks
    return float(np.sum(precision[y_sorted == 1]) / pos)


def log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_true - y_prob) ** 2))


def ece_and_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            conf = float(np.mean(y_prob[mask]))
            acc = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(acc - conf)
            bins_out.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_pred": round(conf, 4),
                "empirical_rate": round(acc, 4),
            })
    return float(ece), bins_out


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def top_k_precision_lift(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.20) -> Tuple[float, float, float]:
    k = max(1, int(round(len(y_true) * frac)))
    order = np.argsort(-y_score, kind="mergesort")[:k]
    prec = float(np.mean(y_true[order]))
    base = float(np.mean(y_true))
    recall = float(np.sum(y_true[order]) / max(np.sum(y_true), 1))
    return prec, recall, prec / max(base, 1e-9)


def f1_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float = 0.5) -> Tuple[float, float, float]:
    pred = (y_score >= thr).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return float(f1), float(prec), float(rec)


def group_kfold_indices(groups: np.ndarray, n_splits: int = 5, seed: int = SEED) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    # Shuffle ties slightly
    tie_noise = rng.random(len(uniq)) * 0.1
    order = np.argsort(-(counts + tie_noise))
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    group_to_fold: Dict = {}
    for idx in order:
        f = int(np.argmin(fold_sizes))
        group_to_fold[uniq[idx]] = f
        fold_sizes[f] += counts[idx]
    assigned = np.array([group_to_fold[g] for g in groups], dtype=np.int64)
    return [np.where(assigned == f)[0] for f in range(n_splits)]


def stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = SEED) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0].copy()
        rng.shuffle(idxs)
        for i, idx in enumerate(idxs):
            folds[i % n_splits].append(int(idx))
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


# ---------------------------------------------------------------------------
# Compact Pure-NumPy Models (JSON-exportable for Browser JS Inference)
# ---------------------------------------------------------------------------
class StandardScalerNP:
    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> dict:
        return {
            "mean": [round(float(v), 6) for v in self.mean_],
            "scale": [round(float(v), 6) for v in self.scale_],
        }


class LogisticL2:
    def __init__(self, reg: float = 1.0) -> None:
        self.reg = reg
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "LogisticL2":
        n, d = X.shape
        w_s = np.ones(n, dtype=np.float64) if sample_weight is None else sample_weight.astype(np.float64)
        w_s_sum = max(float(np.sum(w_s)), 1e-9)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            z = X @ w + b
            p = sigmoid(z)
            # numerically stable logloss
            loss_vec = np.logaddexp(0.0, z) - y * z
            loss = float(np.sum(w_s * loss_vec) / w_s_sum + 0.5 * self.reg / n * np.dot(w, w))
            diff = (p - y) * w_s / w_s_sum
            grad_w = X.T @ diff + (self.reg / n) * w
            grad_b = float(np.sum(diff))
            return loss, np.append(grad_w, grad_b)

        p0 = np.zeros(d + 1, dtype=np.float64)
        pos_rate = float(np.clip(np.mean(y), 1e-4, 1 - 1e-4))
        p0[-1] = math.log(pos_rate / (1.0 - pos_rate))
        res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.coef_ = res.x[:-1]
        self.intercept_ = float(res.x[-1])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def to_dict(self) -> dict:
        return {
            "coef": [round(float(v), 6) for v in self.coef_],
            "intercept": round(float(self.intercept_), 6),
        }


class RidgeNP:
    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeNP":
        y_mean = float(np.mean(y))
        x_mean = np.mean(X, axis=0)
        Xc = X - x_mean
        yc = y - y_mean
        d = X.shape[1]
        A = Xc.T @ Xc + self.alpha * np.eye(d, dtype=np.float64)
        self.coef_ = np.linalg.solve(A, Xc.T @ yc)
        self.intercept_ = y_mean - float(np.dot(x_mean, self.coef_))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef_ + self.intercept_

    def to_dict(self) -> dict:
        return {
            "coef": [round(float(v), 6) for v in self.coef_],
            "intercept": round(float(self.intercept_), 6),
        }


class CompactGBDT:
    """
    Histogram-thresholded second-order Gradient Boosted Trees (XGBoost-style gain).
    Exports ultra-compact JSON trees for zero-dependency browser JS inference.
    """

    def __init__(
        self,
        loss: str = "logloss",
        n_estimators: int = 50,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        min_child_weight: float = 20.0,
        reg_lambda: float = 8.0,
        n_bins: int = 16,
        subsample: float = 0.85,
        colsample: float = 0.85,
        seed: int = SEED,
    ) -> None:
        self.loss = loss
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.n_bins = n_bins
        self.subsample = subsample
        self.colsample = colsample
        self.seed = seed
        self.base_score_: float = 0.0
        self.trees_: List[dict] = []

    def _fit_tree(
        self,
        X: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        idx: np.ndarray,
        feat_candidates: np.ndarray,
        thresholds: List[np.ndarray],
        depth: int,
    ) -> dict:
        G = float(np.sum(g[idx]))
        H = float(np.sum(h[idx]))
        leaf_val = -G / (H + self.reg_lambda)
        if depth >= self.max_depth or len(idx) < 2 * max(int(self.min_child_weight), 5):
            return {"v": round(leaf_val * self.learning_rate, 5)}

        parent_score = (G * G) / (H + self.reg_lambda)
        best_gain = 1e-6
        best_f = -1
        best_t = 0.0
        best_left_mask = None

        Xs = X[idx]
        gs = g[idx]
        hs = h[idx]

        for f in feat_candidates:
            ts = thresholds[f]
            if len(ts) == 0:
                continue
            col = Xs[:, f]
            # Vectorized candidate scan
            for t in ts:
                left = col <= t
                Hl = float(np.sum(hs[left]))
                Hr = H - Hl
                if Hl < self.min_child_weight or Hr < self.min_child_weight:
                    continue
                Gl = float(np.sum(gs[left]))
                Gr = G - Gl
                gain = (Gl * Gl) / (Hl + self.reg_lambda) + (Gr * Gr) / (Hr + self.reg_lambda) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_f = int(f)
                    best_t = float(t)
                    best_left_mask = left

        if best_f < 0 or best_left_mask is None:
            return {"v": round(leaf_val * self.learning_rate, 5)}

        left_idx = idx[best_left_mask]
        right_idx = idx[~best_left_mask]
        return {
            "f": best_f,
            "t": round(best_t, 4),
            "l": self._fit_tree(X, g, h, left_idx, feat_candidates, thresholds, depth + 1),
            "r": self._fit_tree(X, g, h, right_idx, feat_candidates, thresholds, depth + 1),
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CompactGBDT":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        if self.loss == "logloss":
            p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
            self.base_score_ = math.log(p0 / (1.0 - p0))
        else:
            self.base_score_ = float(np.mean(y))

        # Precompute quantile split thresholds per feature
        qs = np.linspace(0.05, 0.95, self.n_bins)
        thresholds: List[np.ndarray] = []
        for f in range(d):
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                thresholds.append(np.array([], dtype=np.float64))
            elif len(uniq) <= self.n_bins:
                thresholds.append(0.5 * (uniq[:-1] + uniq[1:]))
            else:
                ts = np.unique(np.quantile(col, qs))
                thresholds.append(ts)

        raw = np.full(n, self.base_score_, dtype=np.float64)
        self.trees_ = []
        n_rows = max(50, int(round(n * self.subsample)))
        n_cols = max(2, int(round(d * self.colsample)))

        for _ in range(self.n_estimators):
            if self.loss == "logloss":
                p = sigmoid(raw)
                g = p - y
                h = np.maximum(p * (1.0 - p), 1e-4)
            else:
                g = raw - y
                h = np.ones(n, dtype=np.float64)

            row_idx = rng.choice(n, size=min(n_rows, n), replace=False)
            feat_idx = rng.choice(d, size=min(n_cols, d), replace=False)
            tree = self._fit_tree(X, g, h, row_idx, feat_idx, thresholds, 0)
            self.trees_.append(tree)
            raw += self._predict_tree(tree, X)
        return self

    @staticmethod
    def _predict_tree(node: dict, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)
        def walk(n_dict: dict, mask_idx: np.ndarray) -> None:
            if "v" in n_dict:
                out[mask_idx] = n_dict["v"]
                return
            go_left = X[mask_idx, n_dict["f"]] <= n_dict["t"]
            if np.any(go_left):
                walk(n_dict["l"], mask_idx[go_left])
            if np.any(~go_left):
                walk(n_dict["r"], mask_idx[~go_left])
        walk(node, np.arange(X.shape[0]))
        return out

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(X.shape[0], self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            raw += self._predict_tree(tree, X)
        return raw

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(X)
        return sigmoid(raw) if self.loss == "logloss" else raw

    def to_dict(self) -> dict:
        return {
            "loss": self.loss,
            "base_score": round(float(self.base_score_), 6),
            "trees": self.trees_,
        }


# ---------------------------------------------------------------------------
# Pure-NumPy TF-IDF NLP Risk Scorer (compact 80-token vocab for browser JS)
# ---------------------------------------------------------------------------
def tokenize(text: str) -> List[str]:
    if not text:
        return []
    tokens = [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP_WORDS]
    return tokens


class CompactTfidfLogistic:
    def __init__(self, max_features: int = 80, min_df: int = 20, reg: float = 1.5) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.reg = reg
        self.vocab_: List[str] = []
        self.idf_: Optional[np.ndarray] = None
        self.clf_: Optional[LogisticL2] = None

    def fit(self, texts: List[str], y: np.ndarray) -> "CompactTfidfLogistic":
        n = len(texts)
        df_pos: Dict[str, int] = {}
        df_all: Dict[str, int] = {}
        tokenized = [set(tokenize(t)) for t in texts]
        for i, toks in enumerate(tokenized):
            yi = int(y[i])
            for tok in toks:
                df_all[tok] = df_all.get(tok, 0) + 1
                if yi == 1:
                    df_pos[tok] = df_pos.get(tok, 0) + 1

        # Select tokens with highest smoothed log-odds contrast * sqrt(df)
        p_base = (float(np.sum(y)) + 1.0) / (n + 2.0)
        scored = []
        for tok, cnt in df_all.items():
            if cnt < self.min_df:
                continue
            pos_c = df_pos.get(tok, 0)
            p_tok = (pos_c + 1.0) / (cnt + 2.0)
            odds = abs(math.log((p_tok / (1.0 - p_tok)) / (p_base / (1.0 - p_base))))
            scored.append((odds * math.sqrt(cnt), tok, cnt))
        scored.sort(reverse=True)
        self.vocab_ = [t for _, t, _ in scored[: self.max_features]]
        self.idf_ = np.array(
            [math.log((1.0 + n) / (1.0 + df_all[t])) + 1.0 for t in self.vocab_],
            dtype=np.float64,
        )
        X = self.transform(texts)
        self.clf_ = LogisticL2(reg=self.reg).fit(X, y)
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        idx_map = {t: i for i, t in enumerate(self.vocab_)}
        X = np.zeros((len(texts), len(self.vocab_)), dtype=np.float64)
        for row_i, text in enumerate(texts):
            toks = tokenize(text)
            if not toks:
                continue
            counts: Dict[int, int] = {}
            for tok in toks:
                j = idx_map.get(tok)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            if not counts:
                continue
            for j, c in counts.items():
                X[row_i, j] = (1.0 + math.log(c)) * self.idf_[j]
            norm = float(np.linalg.norm(X[row_i]))
            if norm > 1e-9:
                X[row_i] /= norm
        return X

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        return self.clf_.predict_proba(self.transform(texts))

    def to_dict(self) -> dict:
        return {
            "vocab": self.vocab_,
            "idf": [round(float(v), 5) for v in self.idf_],
            "coef": [round(float(v), 5) for v in self.clf_.coef_],
            "intercept": round(float(self.clf_.intercept_), 5),
        }


# ---------------------------------------------------------------------------
# Feature Engineering (shared identically with browser JS inference.js!)
# ---------------------------------------------------------------------------
def build_adoption_features(rows: List[dict]) -> np.ndarray:
    n = len(rows)
    X = np.zeros((n, len(ENGINEERED_ADOPTION_FEATURES)), dtype=np.float64)
    for i, r in enumerate(rows):
        t = int(r["Type"])
        age = max(0.0, float(r["Age"]))
        b1 = int(r["Breed1"])
        b2 = int(r["Breed2"])
        g = int(r["Gender"])
        c1, c2, c3 = int(r["Color1"]), int(r["Color2"]), int(r["Color3"])
        ms = float(r["MaturitySize"])
        fl = float(r["FurLength"])
        vac = int(r["Vaccinated"])
        dew = int(r["Dewormed"])
        ste = int(r["Sterilized"])
        hea = int(r["Health"])
        qty = max(1.0, float(r["Quantity"]))
        fee = max(0.0, float(r["Fee"]))
        vid = float(r["VideoAmt"])
        pho = max(0.0, float(r["PhotoAmt"]))
        name = str(r.get("Name", "") or "").strip()
        desc = str(r.get("Description", "") or "")
        desc_len = float(len(desc.strip()))

        is_cat = 1.0 if t == 2 else 0.0
        is_mixed = 1.0 if (b2 != 0 and b2 != b1) or b1 in (307, 266, 265) else 0.0
        color_cnt = float((1 if c1 > 0 else 0) + (1 if c2 > 0 else 0) + (1 if c3 > 0 else 0))
        vac_yes = 1.0 if vac == 1 else 0.0
        vac_no = 1.0 if vac == 2 else 0.0
        dew_yes = 1.0 if dew == 1 else 0.0
        ste_yes = 1.0 if ste == 1 else 0.0
        ste_no = 1.0 if ste == 2 else 0.0
        h_inj = 1.0 if hea >= 2 else 0.0
        h_ser = 1.0 if hea == 3 else 0.0
        med_gap = (1.0 if vac != 1 else 0.0) + (1.0 if dew != 1 else 0.0) + (1.0 if ste != 1 else 0.0) + h_inj
        has_name = 1.0 if len(name) >= 2 and name.lower() not in {"no name", "none", "unknown"} else 0.0
        age_log = math.log1p(age)
        photo_log = math.log1p(pho)

        X[i] = [
            is_cat,
            age_log,
            1.0 if age <= 3 else 0.0,
            1.0 if age >= 60 else 0.0,
            is_mixed,
            1.0 if g == 2 else 0.0,
            1.0 if g == 3 else 0.0,
            color_cnt,
            ms,
            fl,
            vac_yes,
            vac_no,
            dew_yes,
            ste_yes,
            ste_no,
            h_inj,
            h_ser,
            med_gap,
            math.log1p(qty),
            1.0 if fee == 0 else 0.0,
            math.log1p(fee),
            1.0 if vid > 0 else 0.0,
            photo_log,
            has_name,
            math.log1p(desc_len),
            1.0 if desc_len < 40 else 0.0,
            h_inj * age_log,
            photo_log * age_log,
        ]
    return X


def pairwise_pawpularity_features(X12: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    pairs: List[Tuple[int, int]] = []
    cols = [X12]
    for i in range(12):
        for j in range(i + 1, 12):
            pairs.append((i, j))
            cols.append((X12[:, i] * X12[:, j])[:, None])
    return np.hstack(cols), pairs


# ---------------------------------------------------------------------------
# Auto-Detect Official Kaggle Starter CSVs OR Generate Schema-Faithful Data
# ---------------------------------------------------------------------------
def locate_kaggle_csvs() -> Tuple[Optional[Path], Optional[Path]]:
    search_roots: List[Path] = []
    env_dir = os.environ.get("PETFINDER_DATA_DIR")
    if env_dir:
        search_roots.append(Path(env_dir))
    search_roots.extend([
        Path("/kaggle/input"),
        ROOT / "data_raw",
    ])
    adopt_path: Optional[Path] = None
    paw_path: Optional[Path] = None
    paw_core_flags = set(PAWPULARITY_FLAGS[1:])  # Eyes..Blur
    adopt_core_cols = {"Type", "Age", "Breed1"}

    for base in search_roots:
        if not base.exists():
            continue
        csv_paths = sorted(
            base.rglob("*.csv"),
            key=lambda p: (0 if "train" in p.name.lower() else 1, str(p)),
        )
        for p in csv_paths:
            if adopt_path is not None and paw_path is not None:
                return adopt_path, paw_path
            try:
                with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    header = [col.strip().lstrip("\ufeff") for col in next(csv.reader(f), [])]
                hset = set(header)
                if adopt_path is None and "AdoptionSpeed" in hset and adopt_core_cols.issubset(hset):
                    adopt_path = p
                elif (
                    paw_path is None
                    and "Pawpularity" in hset
                    and paw_core_flags.issubset(hset)
                    and ("Subject Focus" in hset or "Focus" in hset)
                ):
                    paw_path = p
            except OSError:
                continue
    return adopt_path, paw_path


def load_adoption_csv(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "PetID": r.get("PetID", ""),
                "Type": int(float(r.get("Type") or 1)),
                "Name": r.get("Name", ""),
                "Age": int(float(r.get("Age") or 0)),
                "Breed1": int(float(r.get("Breed1") or 0)),
                "Breed2": int(float(r.get("Breed2") or 0)),
                "Gender": int(float(r.get("Gender") or 1)),
                "Color1": int(float(r.get("Color1") or 0)),
                "Color2": int(float(r.get("Color2") or 0)),
                "Color3": int(float(r.get("Color3") or 0)),
                "MaturitySize": int(float(r.get("MaturitySize") or 0)),
                "FurLength": int(float(r.get("FurLength") or 0)),
                "Vaccinated": int(float(r.get("Vaccinated") or 3)),
                "Dewormed": int(float(r.get("Dewormed") or 3)),
                "Sterilized": int(float(r.get("Sterilized") or 3)),
                "Health": int(float(r.get("Health") or 1)),
                "Quantity": int(float(r.get("Quantity") or 1)),
                "Fee": int(float(r.get("Fee") or 0)),
                "State": int(float(r.get("State") or 0)),
                "RescuerID": r.get("RescuerID", "unknown"),
                "VideoAmt": int(float(r.get("VideoAmt") or 0)),
                "Description": r.get("Description", ""),
                "PhotoAmt": int(float(r.get("PhotoAmt") or 0)),
                "AdoptionSpeed": int(float(r["AdoptionSpeed"])),
            })
    return rows


def load_pawpularity_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [c.strip().lstrip("\ufeff") for c in (reader.fieldnames or [])]
        reader.fieldnames = fieldnames
        focus_col = "Subject Focus" if "Subject Focus" in fieldnames else "Focus"
        ordered_cols = [focus_col] + PAWPULARITY_FLAGS[1:]
        for r in reader:
            xs.append([float(r[c]) for c in ordered_cols])
            ys.append(float(r["Pawpularity"]))
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)


def generate_synthetic_adoption(n: int = 14993, seed: int = SEED) -> List[dict]:
    """
    Schema-faithful synthetic benchmark matching the exact 23 columns + PetID
    of petfinder-adoption-prediction/train.csv (14,993 rows).
    Realistic non-linear effects + RescuerID clusters + noisy text descriptions.
    """
    rng = np.random.default_rng(seed)
    states = [41326, 41401, 41327, 41330, 41336, 41324, 41325, 41332, 41335, 41342, 41345, 41361, 41367, 41415]
    state_p = np.array([0.36, 0.25, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01])
    state_p /= state_p.sum()

    rescuers = [f"res_{i:04d}" for i in range(620)]
    resc_weights = rng.lognormal(mean=0.0, sigma=1.15, size=len(rescuers))
    resc_weights /= resc_weights.sum()
    resc_effect = rng.normal(0.0, 0.35, size=len(rescuers))

    pos_phrases = [
        "friendly playful healthy house trained loves kids cuddly gentle energetic active",
        "vaccinated microchipped affectionate calm indoor trained litter box ready home",
        "sweet cheerful vaccinated dewormed enjoys walks good with cats obedient",
        "rescue puppy kitten sociable smart eager to learn happy clean coat",
    ]
    slow_phrases = [
        "shy timid nervous needs patient experienced adopter recovering wound medication",
        "stray found roadside abandoned senior blind leg injury shelter foster urgent",
        "scared humans requires fenced compound slow introduction treatment follow up",
        "quiet older guard dog cautious around strangers long stay sanctuary case",
    ]
    neutral_phrases = [
        "available for adoption in malaysia whatsapp for viewing appointment",
        "rescuing local street animals looking for responsible lifelong family",
        "no breeding allowed strict screening house check applies before adoption",
        "contact rescuer directly details shared after screening form completed",
    ]
    sample_names = ["Milo", "Boba", "Kopi", "Luna", "Oreo", "Mochi", "Simba", "Pepper", "Biscuit", "Kaya", "Nala", "Buddy", ""]

    rows = []
    for i in range(n):
        t = int(rng.choice([1, 2], p=[0.54, 0.46]))
        age = int(np.clip(np.round(rng.lognormal(mean=2.05, sigma=1.15)), 1, 180))
        if t == 1:
            is_mix = rng.random() < 0.62
            b1 = 307 if is_mix else int(rng.choice([213, 141, 178, 189, 205, 119, 78]))
            b2 = 0 if (rng.random() < 0.68 or not is_mix) else int(rng.choice([307, 213, 141, 178]))
        else:
            is_mix = rng.random() < 0.68
            b1 = 266 if is_mix else int(rng.choice([265, 292, 285, 243, 254, 247]))
            b2 = 0 if (rng.random() < 0.72 or not is_mix) else 266

        gender = int(rng.choice([1, 2, 3], p=[0.37, 0.49, 0.14]))
        c1 = int(rng.choice([1, 2, 3, 4, 5, 6, 7], p=[0.28, 0.24, 0.12, 0.10, 0.08, 0.10, 0.08]))
        c2 = 0 if rng.random() < 0.42 else int(rng.integers(1, 8))
        c3 = 0 if (c2 == 0 or rng.random() < 0.72) else int(rng.integers(1, 8))
        ms = int(rng.choice([1, 2, 3, 4], p=[0.22, 0.61, 0.15, 0.02]))
        fl = int(rng.choice([1, 2, 3], p=[0.59, 0.34, 0.07]))
        vac = int(rng.choice([1, 2, 3], p=[0.39, 0.48, 0.13]))
        dew = int(rng.choice([1, 2, 3], p=[0.55, 0.33, 0.12]))
        ste = int(rng.choice([1, 2, 3], p=[0.21, 0.67, 0.12]))
        health = int(rng.choice([1, 2, 3], p=[0.94, 0.048, 0.012]))
        qty = 1 if gender != 3 else int(rng.choice([2, 3, 4, 5, 6], p=[0.42, 0.27, 0.16, 0.10, 0.05]))
        fee = 0 if rng.random() < 0.78 else int(rng.choice([20, 30, 50, 80, 100, 150, 200, 300, 500], p=[0.1, 0.1, 0.25, 0.1, 0.15, 0.12, 0.1, 0.05, 0.03]))
        state = int(rng.choice(states, p=state_p))
        r_idx = int(rng.choice(len(rescuers), p=resc_weights))
        resc_id = rescuers[r_idx]
        vid = 0 if rng.random() < 0.91 else int(rng.integers(1, 3))
        pho = int(np.clip(np.round(rng.lognormal(mean=1.1, sigma=0.75)), 0, 18))
        name = str(rng.choice(sample_names, p=[0.09]*12 + [0.00] if False else [0.075]*12 + [0.10]))

        # Realistic underlying slow-adoption latent score (with significant irreducible noise!)
        latent = (
            -0.85
            + 0.42 * math.log1p(age)
            - 0.38 * (1.0 if age <= 3 else 0.0)
            + 0.45 * (1.0 if age >= 48 else 0.0)
            + 0.34 * (1.0 if is_mix else 0.0)
            - 0.28 * (1.0 if t == 2 else 0.0)
            + 0.18 * (1.0 if gender == 2 else 0.0)
            + 0.25 * (1.0 if gender == 3 else 0.0)
            + 0.24 * (1.0 if ms >= 3 else 0.0)
            - 0.16 * (1.0 if fl == 3 else 0.0)
            + 0.28 * (1.0 if vac == 2 else 0.0)
            + 0.32 * (1.0 if ste == 2 and age > 6 else 0.0)
            - 0.18 * (1.0 if ste == 1 else 0.0)
            + 0.65 * (1.0 if health == 2 else 0.0)
            + 1.15 * (1.0 if health == 3 else 0.0)
            + 0.14 * math.log1p(qty - 1)
            + (0.28 if fee >= 150 else (-0.08 if fee == 0 else 0.05))
            - 0.28 * math.log1p(pho)
            + (0.35 if pho == 0 else 0.0)
            - 0.18 * (1.0 if vid > 0 else 0.0)
            + (0.22 if name == "" else 0.0)
            + resc_effect[r_idx]
            + 0.12 * (1.0 if state not in (41326, 41401) else 0.0)
            + 0.30 * (1.0 if (health >= 2 and age > 12) else 0.0)
        )
        # Convert to 0-4 speed via noisy ordered thresholds (~28% Speed 4 like real data)
        noisy = latent + rng.normal(0.0, 1.38)
        if noisy < -1.35:
            speed = 0
        elif noisy < -0.15:
            speed = 1
        elif noisy < 0.85:
            speed = 2
        elif noisy < 1.55:
            speed = 3
        else:
            speed = 4

        # Build realistic noisy description weakly correlated with latent urgency
        parts = [str(rng.choice(neutral_phrases))]
        if rng.random() < 0.82:
            p_slow = float(sigmoid(np.array([latent * 0.75 + rng.normal(0, 0.9)]))[0])
            if rng.random() < p_slow:
                parts.append(str(rng.choice(slow_phrases)))
            else:
                parts.append(str(rng.choice(pos_phrases)))
        if rng.random() < 0.16:
            desc = ""
        elif rng.random() < 0.12:
            desc = "Call for details."
        else:
            desc = " ".join(parts)

        rows.append({
            "PetID": f"syn_{i:05d}",
            "Type": t,
            "Name": name,
            "Age": age,
            "Breed1": b1,
            "Breed2": b2,
            "Gender": gender,
            "Color1": c1,
            "Color2": c2,
            "Color3": c3,
            "MaturitySize": ms,
            "FurLength": fl,
            "Vaccinated": vac,
            "Dewormed": dew,
            "Sterilized": ste,
            "Health": health,
            "Quantity": qty,
            "Fee": fee,
            "State": state,
            "RescuerID": resc_id,
            "VideoAmt": vid,
            "Description": desc,
            "PhotoAmt": pho,
            "AdoptionSpeed": speed,
        })
    return rows


def generate_synthetic_pawpularity(n: int = 9912, seed: int = SEED + 7) -> Tuple[np.ndarray, np.ndarray]:
    """
    Schema-faithful synthetic benchmark matching the exact 12 binary flags and
    score distribution (~mean 38.0, std ~20.6, realistic weak metadata signal)
    of petfinder-pawpularity-score/train.csv (9,912 rows).
    """
    rng = np.random.default_rng(seed)
    probs = np.array([0.028, 0.772, 0.904, 0.861, 0.010, 0.068, 0.129, 0.049, 0.166, 0.172, 0.061, 0.070])
    X = (rng.random((n, 12)) < probs).astype(np.float64)
    # Realistic modest signal + pairwise interactions + heavy visual noise
    w = np.array([1.8, 3.1, 2.7, 1.9, 2.4, 2.6, 1.4, -4.3, -1.6, -2.5, -5.1, -6.2])
    y = 33.8 + X @ w
    # Non-linear interactions: sharp Face+Eyes bonus; Collage+Info compounding penalty; Blur+Occlusion
    y += 2.8 * X[:, 1] * X[:, 2] * (1.0 - X[:, 11])
    y -= 3.2 * X[:, 7] * X[:, 10]
    y -= 2.4 * X[:, 9] * X[:, 11]
    y += 2.2 * X[:, 3] * X[:, 0]
    # Heavy irreducible noise matching real PetFinder Pawpularity metadata-only variance
    y += rng.normal(0.0, 20.1, size=n)
    y = np.clip(np.round(y), 1.0, 100.0)
    return X, y


def generate_synthetic_bot_sessions(n: int = 12000, seed: int = SEED + 19) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Documented synthetic session-window telemetry benchmark for testing
    anti-bot filtering before CSR sponsor-matched payouts release.
    Includes realistic overlapping gray zones (skimming mobile humans, campus NAT
    IP sharing, proxy-rotating evasive bots) and 1.5% label noise so validation
    reflects real operational false-positive / false-negative tradeoffs.

    Archetypes:
      0 = organic_share (58%)          -> is_bot = 0
      1 = viral_whatsapp_appeal (14%)  -> is_bot = 0 (HARD NEGATIVE: high velocity!)
      2 = slow_scraper_bot (12%)       -> is_bot = 1 (HARD POSITIVE: low velocity + proxy jitter)
      3 = coordinated_click_farm (16%) -> is_bot = 1
    """
    rng = np.random.default_rng(seed)
    archetypes = rng.choice([0, 1, 2, 3], size=n, p=[0.58, 0.14, 0.12, 0.16])
    X = np.zeros((n, len(BOT_FEATURE_NAMES)), dtype=np.float64)
    y = (archetypes >= 2).astype(np.int64)

    for i, a in enumerate(archetypes):
        if a == 0:  # organic share (some mobile skimmers bounce fast)
            epm = rng.lognormal(1.35, 0.78)
            cv = rng.normal(0.95, 0.34)
            ent = rng.normal(2.25, 0.58)
            ref = rng.beta(4.2, 3.0)
            ua = rng.normal(2.05, 0.58)
            dwell = rng.lognormal(3.15, 0.85)
            zscr = rng.beta(2.2, 4.2)
            subnet = rng.beta(2.2, 4.8)
            night = rng.beta(1.9, 4.8)
            donor = rng.beta(1.7, 8.5)
        elif a == 1:  # genuine viral WhatsApp/IG rescue appeal (high velocity + NAT clusters)
            epm = rng.lognormal(3.55, 0.58)
            cv = rng.normal(0.76, 0.30)
            ent = rng.normal(1.95, 0.56)
            ref = rng.beta(3.2, 4.0)
            ua = rng.normal(1.88, 0.54)
            dwell = rng.lognormal(2.65, 0.82)
            zscr = rng.beta(2.8, 3.8)
            subnet = rng.beta(3.2, 4.2)
            night = rng.beta(2.5, 4.2)
            donor = rng.beta(1.5, 8.2)
        elif a == 2:  # slow evasive bot (mimics moderate velocity & jittered dwell)
            epm = rng.lognormal(1.95, 0.65)
            cv = rng.normal(0.56, 0.28)
            ent = rng.normal(1.42, 0.54)
            ref = rng.beta(2.4, 4.6)
            ua = rng.normal(1.42, 0.56)
            dwell = rng.lognormal(1.95, 0.80)
            zscr = rng.beta(4.0, 2.8)
            subnet = rng.beta(3.6, 3.1)
            night = rng.beta(2.8, 3.5)
            donor = rng.beta(0.8, 12.0)
        else:  # coordinated click farm (mix of blatant + residential-proxy farms)
            epm = rng.lognormal(3.85, 0.68)
            cv = rng.normal(0.42, 0.26)
            ent = rng.normal(1.18, 0.52)
            ref = rng.beta(1.9, 5.2)
            ua = rng.normal(1.25, 0.55)
            dwell = rng.lognormal(1.55, 0.82)
            zscr = rng.beta(5.2, 2.5)
            subnet = rng.beta(4.8, 2.6)
            night = rng.beta(3.3, 3.0)
            donor = rng.beta(0.65, 14.0)

        X[i] = [
            float(np.clip(epm, 0.5, 250.0)),
            float(np.clip(cv, 0.03, 2.5)),
            float(np.clip(ent, 0.05, 3.8)),
            float(np.clip(ref, 0.01, 1.0)),
            float(np.clip(ua, 0.05, 3.6)),
            float(np.clip(dwell, 0.3, 240.0)),
            float(np.clip(zscr, 0.0, 1.0)),
            float(np.clip(subnet, 0.0, 1.0)),
            float(np.clip(night, 0.0, 1.0)),
            float(np.clip(donor, 0.0, 1.0)),
        ]
    # Simulate ~1.5% noisy/disputed audit labels
    flip = rng.random(n) < 0.015
    y_noisy = np.where(flip, 1 - y, y)
    return X, y_noisy, archetypes


# ---------------------------------------------------------------------------
# Training & Cross-Validation Orchestration
# ---------------------------------------------------------------------------
def train_model_a(rows: List[dict]) -> Tuple[dict, dict]:
    print(f"[Model A] Adoption-Urgency Scorer — n={len(rows)} rows")
    X = build_adoption_features(rows)
    texts = [r.get("Description", "") for r in rows]
    speed = np.array([r["AdoptionSpeed"] for r in rows], dtype=np.float64)
    y = (speed == 4).astype(np.int64)
    groups = np.array([r.get("RescuerID", f"g_{i}") for i, r in enumerate(rows)])
    folds = group_kfold_indices(groups, n_splits=5, seed=SEED)

    oof_prior = np.zeros(len(rows))
    oof_lr = np.zeros(len(rows))
    oof_lr_logit = np.zeros(len(rows))
    oof_gbdt = np.zeros(len(rows))
    oof_gbdt_logit = np.zeros(len(rows))
    oof_nlp = np.zeros(len(rows))
    oof_nlp_logit = np.zeros(len(rows))
    oof_speed_pred = np.zeros(len(rows))

    for f_i, va_idx in enumerate(folds):
        mask = np.ones(len(rows), dtype=bool)
        mask[va_idx] = False
        tr_idx = np.where(mask)[0]

        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr = y[tr_idx]
        s_tr = speed[tr_idx]
        oof_prior[va_idx] = float(np.mean(y_tr))

        sc = StandardScalerNP().fit(X_tr)
        X_tr_s, X_va_s = sc.transform(X_tr), sc.transform(X_va)

        lr = LogisticL2(reg=5.0).fit(X_tr_s, y_tr)
        oof_lr_logit[va_idx] = lr.decision_function(X_va_s)
        oof_lr[va_idx] = sigmoid(oof_lr_logit[va_idx])

        gbdt = CompactGBDT(
            loss="logloss", n_estimators=65, learning_rate=0.07, max_depth=3,
            min_child_weight=20.0, reg_lambda=6.0, n_bins=16, seed=SEED + f_i,
        ).fit(X_tr, y_tr)
        oof_gbdt_logit[va_idx] = gbdt.predict_raw(X_va)
        oof_gbdt[va_idx] = sigmoid(oof_gbdt_logit[va_idx])

        tr_texts = [texts[k] for k in tr_idx]
        va_texts = [texts[k] for k in va_idx]
        nlp = CompactTfidfLogistic(max_features=70, min_df=25, reg=2.0).fit(tr_texts, y_tr)
        oof_nlp_logit[va_idx] = nlp.clf_.decision_function(nlp.transform(va_texts))
        oof_nlp[va_idx] = sigmoid(oof_nlp_logit[va_idx])

        sp_ridge = RidgeNP(alpha=20.0).fit(X_tr_s, s_tr)
        oof_speed_pred[va_idx] = np.clip(sp_ridge.predict(X_va_s), 0.0, 4.0)

    # Fit blend weights strictly inside outer CV folds (minimize OOF log-loss on simplex)
    stack_logits = np.column_stack([oof_gbdt_logit, oof_lr_logit, oof_nlp_logit])
    oof_blend_uncal = np.zeros(len(rows))
    oof_blend_cal = np.zeros(len(rows))
    fold_weights = []
    for va_idx in folds:
        mask = np.ones(len(rows), dtype=bool)
        mask[va_idx] = False
        tr_idx = np.where(mask)[0]

        def _obj(w_raw: np.ndarray) -> float:
            w = np.maximum(w_raw, 0.0)
            s = np.sum(w)
            w = w / s if s > 0 else np.array([0.5, 0.5, 0.0])
            z = stack_logits[tr_idx] @ w
            return float(np.mean(np.logaddexp(0.0, z) - y[tr_idx] * z))

        res = minimize(_obj, np.array([0.45, 0.45, 0.10]), bounds=[(0.0, 1.0)] * 3, method="L-BFGS-B")
        w_opt = res.x / max(np.sum(res.x), 1e-9)
        fold_weights.append(w_opt)
        z_va = stack_logits[va_idx] @ w_opt
        oof_blend_uncal[va_idx] = sigmoid(z_va)
        z_tr = stack_logits[tr_idx] @ w_opt
        platt = LogisticL2(reg=0.1).fit(z_tr[:, None], y[tr_idx])
        oof_blend_cal[va_idx] = platt.predict_proba(z_va[:, None])

    w_mean = np.mean(fold_weights, axis=0)
    w_mean = w_mean / np.sum(w_mean)
    raw_blend_logit = stack_logits @ w_mean

    def summarize(name: str, probs: np.ndarray) -> dict:
        ece_val, _ = ece_and_bins(y, probs, 10)
        p20, r20, lift20 = top_k_precision_lift(y, probs, 0.20)
        return {
            "model": name,
            "roc_auc": round(roc_auc(y, probs), 4),
            "pr_auc": round(average_precision(y, probs), 4),
            "log_loss": round(log_loss(y, probs), 4),
            "brier": round(brier_score(y, probs), 4),
            "ece": round(ece_val, 4),
            "top20_precision": round(p20, 4),
            "top20_recall": round(r20, 4),
            "top20_lift": round(lift20, 3),
        }

    ece_final, cal_bins = ece_and_bins(y, oof_blend_cal, 10)
    comparisons = [
        summarize("Prior Mean Baseline", oof_prior),
        summarize("L2 Logistic (Tabular)", oof_lr),
        summarize("TF-IDF Logistic (Description)", oof_nlp),
        summarize("Compact GBDT (Tabular)", oof_gbdt),
        summarize("Hybrid Blend (Uncalibrated)", oof_blend_uncal),
        summarize("Hybrid Blend (Nested Platt Calibrated)", oof_blend_cal),
    ]

    # Honest Error Analysis slices
    def slice_err(label: str, mask: np.ndarray) -> dict:
        cnt = int(np.sum(mask))
        if cnt < 20:
            return {"slice": label, "n": cnt, "actual_rate": None, "pred_mean": None, "brier": None}
        return {
            "slice": label,
            "n": cnt,
            "actual_rate": round(float(np.mean(y[mask])), 4),
            "pred_mean": round(float(np.mean(oof_blend_cal[mask])), 4),
            "brier": round(brier_score(y[mask], oof_blend_cal[mask]), 4),
            "auc": round(roc_auc(y[mask], oof_blend_cal[mask]), 4),
        }

    ages = np.array([r["Age"] for r in rows])
    types = np.array([r["Type"] for r in rows])
    healths = np.array([r["Health"] for r in rows])
    stes = np.array([r["Sterilized"] for r in rows])
    fees = np.array([r["Fee"] for r in rows])
    dlen = np.array([len(str(r.get("Description", "") or "").strip()) for r in rows])

    error_slices = [
        slice_err("Dogs (Type=1)", types == 1),
        slice_err("Cats (Type=2)", types == 2),
        slice_err("Babies (<=3 mo)", ages <= 3),
        slice_err("Adults (13-36 mo)", (ages >= 13) & (ages <= 36)),
        slice_err("Seniors (>36 mo)", ages > 36),
        slice_err("Healthy (Health=1)", healths == 1),
        slice_err("Injured (Health>=2)", healths >= 2),
        slice_err("Sterilized=Yes", stes == 1),
        slice_err("Sterilized=No", stes == 2),
        slice_err("Fee=RM0", fees == 0),
        slice_err("Fee>RM0", fees > 0),
        slice_err("Short Desc (<40 chars)", dlen < 40),
    ]

    # Fit final models on 100% data for browser export
    full_sc = StandardScalerNP().fit(X)
    Xs = full_sc.transform(X)
    final_lr = LogisticL2(reg=5.0).fit(Xs, y)
    final_gbdt = CompactGBDT(
        loss="logloss", n_estimators=65, learning_rate=0.07, max_depth=3,
        min_child_weight=20.0, reg_lambda=6.0, n_bins=16, seed=SEED,
    ).fit(X, y)
    final_nlp = CompactTfidfLogistic(max_features=70, min_df=25, reg=2.0).fit(texts, y)
    final_platt = LogisticL2(reg=0.1).fit(raw_blend_logit[:, None], y)
    final_speed = RidgeNP(alpha=20.0).fit(Xs, speed)

    artifact = {
        "feature_names": ENGINEERED_ADOPTION_FEATURES,
        "blend_weights": {
            "gbdt": round(float(w_mean[0]), 4),
            "logistic": round(float(w_mean[1]), 4),
            "nlp": round(float(w_mean[2]), 4),
        },
        "scaler": full_sc.to_dict(),
        "logistic": final_lr.to_dict(),
        "gbdt": final_gbdt.to_dict(),
        "nlp_tfidf": final_nlp.to_dict(),
        "platt": final_platt.to_dict(),
        "speed_ridge": final_speed.to_dict(),
    }
    report = {
        "n_rows": len(rows),
        "positive_rate_speed4": round(float(np.mean(y)), 4),
        "cv_scheme": "5-fold GroupKFold by RescuerID (prevents shelter template leakage)",
        "speed_regression_rmse": round(rmse(speed, oof_speed_pred), 4),
        "speed_regression_mae": round(mae(speed, oof_speed_pred), 4),
        "comparisons": comparisons,
        "calibration_bins": cal_bins,
        "ece_final": round(ece_final, 4),
        "error_slices": error_slices,
    }
    return artifact, report


def train_model_b(X12: np.ndarray, y: np.ndarray) -> Tuple[dict, dict]:
    print(f"[Model B] Pawpularity Photo Uplift — n={len(y)} rows")
    X_pair, pairs = pairwise_pawpularity_features(X12)
    # 5-fold stratified on 10 quantile bins
    edges = np.quantile(y, np.linspace(0, 1, 11))
    bins = np.clip(np.digitize(y, edges[1:-1]), 0, 9)
    folds = stratified_kfold_indices(bins, n_splits=5, seed=SEED)

    oof_mean = np.zeros(len(y))
    oof_ridge = np.zeros(len(y))
    oof_pair = np.zeros(len(y))
    oof_gbdt = np.zeros(len(y))

    for f_i, va_idx in enumerate(folds):
        mask = np.ones(len(y), dtype=bool)
        mask[va_idx] = False
        tr_idx = np.where(mask)[0]
        y_tr = y[tr_idx]
        oof_mean[va_idx] = float(np.mean(y_tr))
        oof_ridge[va_idx] = RidgeNP(alpha=20.0).fit(X12[tr_idx], y_tr).predict(X12[va_idx])
        oof_pair[va_idx] = RidgeNP(alpha=360.0).fit(X_pair[tr_idx], y_tr).predict(X_pair[va_idx])
        oof_gbdt[va_idx] = CompactGBDT(
            loss="squared_error", n_estimators=36, learning_rate=0.07, max_depth=3,
            min_child_weight=35.0, reg_lambda=25.0, n_bins=2, seed=SEED + f_i,
        ).fit(X12[tr_idx], y_tr).predict(X12[va_idx])

    # Fit non-negative convex blend strictly inside folds (prevent overfitting)
    stack_b = np.column_stack([oof_pair, oof_gbdt])
    oof_blend = np.zeros(len(y))
    w_b_folds = []
    for va_idx in folds:
        mask = np.ones(len(y), dtype=bool)
        mask[va_idx] = False
        tr_idx = np.where(mask)[0]
        def _obj_b(w_s: np.ndarray) -> float:
            w = float(w_s[0])
            pred = w * stack_b[tr_idx, 0] + (1.0 - w) * stack_b[tr_idx, 1]
            return float(np.mean((y[tr_idx] - pred) ** 2))
        res_b = minimize(_obj_b, np.array([0.85]), bounds=[(0.0, 1.0)], method="L-BFGS-B")
        wb = float(res_b.x[0])
        w_b_folds.append(wb)
        oof_blend[va_idx] = wb * stack_b[va_idx, 0] + (1.0 - wb) * stack_b[va_idx, 1]
    w_pair_opt = float(np.mean(w_b_folds))
    w_gbdt_opt = 1.0 - w_pair_opt

    def reg_row(name: str, pred: np.ndarray) -> dict:
        return {
            "model": name,
            "rmse": round(rmse(y, pred), 4),
            "mae": round(mae(y, pred), 4),
            "r2": round(r2_score(y, pred), 4),
        }

    comparisons = [
        reg_row("Mean Baseline", oof_mean),
        reg_row("Ridge (12 Main Effects)", oof_ridge),
        reg_row("Ridge (Main + 66 Pairwise, alpha=360)", oof_pair),
        reg_row("Compact GBDT (depth 3)", oof_gbdt),
        reg_row("CV-Weighted Blend (Pairwise + GBDT)", oof_blend),
    ]

    resid = np.abs(y - oof_blend)
    quantiles = np.quantile(resid, [0.5, 0.75, 0.90, 0.95])

    # Fit full models for JS export
    full_ridge_main = RidgeNP(alpha=20.0).fit(X12, y)
    full_pair = RidgeNP(alpha=360.0).fit(X_pair, y)
    full_gbdt = CompactGBDT(
        loss="squared_error", n_estimators=36, learning_rate=0.07, max_depth=3,
        min_child_weight=35.0, reg_lambda=25.0, n_bins=2, seed=SEED,
    ).fit(X12, y)

    artifact = {
        "flags": PAWPULARITY_FLAGS,
        "flag_rates": [round(float(np.mean(X12[:, i])), 4) for i in range(12)],
        "main_ridge": full_ridge_main.to_dict(),
        "pairwise_indices": [[a, b] for a, b in pairs],
        "pairwise_ridge": full_pair.to_dict(),
        "gbdt": full_gbdt.to_dict(),
        "blend_weights": {
            "pairwise_ridge": round(w_pair_opt, 4),
            "gbdt": round(w_gbdt_opt, 4),
        },
    }
    report = {
        "n_rows": len(y),
        "target_mean": round(float(np.mean(y)), 3),
        "target_std": round(float(np.std(y)), 3),
        "cv_scheme": "5-fold Stratified-Binned KFold (10 quantile bins)",
        "comparisons": comparisons,
        "abs_error_quantiles": {
            "p50": round(float(quantiles[0]), 3),
            "p75": round(float(quantiles[1]), 3),
            "p90": round(float(quantiles[2]), 3),
            "p95": round(float(quantiles[3]), 3),
        },
        "note": "Metadata flags capture photography hygiene only; real pixel quality drives most variance.",
    }
    return artifact, report


def train_model_c() -> Tuple[dict, dict]:
    X, y, archetypes = generate_synthetic_bot_sessions(n=12000, seed=SEED + 19)
    print(f"[Model C] Anti-Bot Engagement Guard — n={len(y)} synthetic session-windows")
    folds = stratified_kfold_indices(y, n_splits=5, seed=SEED)

    oof_rule = np.zeros(len(y))
    oof_lr = np.zeros(len(y))
    oof_gbdt = np.zeros(len(y))

    for f_i, va_idx in enumerate(folds):
        mask = np.ones(len(y), dtype=bool)
        mask[va_idx] = False
        tr_idx = np.where(mask)[0]
        # Naive velocity-only baseline rule (what breaks genuine viral appeals!)
        oof_rule[va_idx] = (X[va_idx, 0] > 40.0).astype(np.float64)
        sc = StandardScalerNP().fit(X[tr_idx])
        lr = LogisticL2(reg=2.0).fit(sc.transform(X[tr_idx]), y[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(sc.transform(X[va_idx]))
        gbdt = CompactGBDT(
            loss="logloss", n_estimators=36, learning_rate=0.10, max_depth=3,
            min_child_weight=18.0, reg_lambda=6.0, n_bins=12, seed=SEED + f_i,
        ).fit(X[tr_idx], y[tr_idx])
        oof_gbdt[va_idx] = gbdt.predict(X[va_idx])

    oof_blend = 0.60 * oof_gbdt + 0.40 * oof_lr
    viral_mask = archetypes == 1
    slow_bot_mask = archetypes == 2

    def bot_row(name: str, probs: np.ndarray) -> dict:
        f1, prec, rec = f1_at_threshold(y, probs, 0.5)
        human_fp = float(np.mean((probs[y == 0] >= 0.5)))
        viral_fp = float(np.mean((probs[viral_mask] >= 0.5)))
        slow_recall = float(np.mean((probs[slow_bot_mask] >= 0.5)))
        return {
            "model": name,
            "roc_auc": round(roc_auc(y, probs), 4),
            "pr_auc": round(average_precision(y, probs), 4),
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "overall_human_fpr": round(human_fp, 4),
            "viral_whatsapp_fpr": round(viral_fp, 4),
            "slow_bot_recall": round(slow_recall, 4),
        }

    comparisons = [
        bot_row("Naive Velocity Rule (events/min > 40)", oof_rule),
        bot_row("L2 Logistic (10 Telemetry Signals)", oof_lr),
        bot_row("Compact GBDT (depth 3)", oof_gbdt),
        bot_row("Hybrid Guard (GBDT + Logistic)", oof_blend),
    ]

    full_sc = StandardScalerNP().fit(X)
    full_lr = LogisticL2(reg=2.0).fit(full_sc.transform(X), y)
    full_gbdt = CompactGBDT(
        loss="logloss", n_estimators=36, learning_rate=0.10, max_depth=3,
        min_child_weight=18.0, reg_lambda=6.0, n_bins=12, seed=SEED,
    ).fit(X, y)

    artifact = {
        "feature_names": BOT_FEATURE_NAMES,
        "scaler": full_sc.to_dict(),
        "logistic": full_lr.to_dict(),
        "gbdt": full_gbdt.to_dict(),
        "blend_weights": {"gbdt": 0.60, "logistic": 0.40},
        "thresholds": {"auto_eligible_max": 0.35, "shadow_hold_max": 0.70},
    }
    report = {
        "n_rows": len(y),
        "bot_rate": round(float(np.mean(y)), 4),
        "data_source": "SYNTHETIC_ENGAGEMENT_LOG",
        "archetypes": {
            "organic_share": int(np.sum(archetypes == 0)),
            "viral_whatsapp_appeal": int(np.sum(archetypes == 1)),
            "slow_scraper_bot": int(np.sum(archetypes == 2)),
            "coordinated_click_farm": int(np.sum(archetypes == 3)),
        },
        "comparisons": comparisons,
    }
    return artifact, report


def main() -> None:
    t0 = time.time()
    adopt_csv, paw_csv = locate_kaggle_csvs()

    if adopt_csv:
        adopt_source = "KAGGLE_OFFICIAL_STARTER_CSV"
        print(f"[Data] Model A (Adoption) using OFFICIAL Kaggle CSV: {adopt_csv}")
        adopt_rows = load_adoption_csv(adopt_csv)
    else:
        adopt_source = "SYNTHETIC_BENCHMARK_OFFLINE"
        print("[Data] Model A (Adoption) CSV not mounted locally — using SCHEMA-FAITHFUL SYNTHETIC BENCHMARK.")
        adopt_rows = generate_synthetic_adoption(n=14993, seed=SEED)

    if paw_csv:
        paw_source = "KAGGLE_OFFICIAL_STARTER_CSV"
        print(f"[Data] Model B (Pawpularity) using OFFICIAL Kaggle CSV: {paw_csv}")
        paw_X, paw_y = load_pawpularity_csv(paw_csv)
    else:
        paw_source = "SYNTHETIC_BENCHMARK_OFFLINE"
        print("[Data] Model B (Pawpularity) CSV not mounted locally — using SCHEMA-FAITHFUL SYNTHETIC BENCHMARK.")
        paw_X, paw_y = generate_synthetic_pawpularity(n=9912, seed=SEED + 7)

    if adopt_csv and paw_csv:
        source_mode = "KAGGLE_OFFICIAL_STARTER_CSV"
    elif adopt_csv or paw_csv:
        source_mode = "PARTIAL_KAGGLE_OFFICIAL_CSV"
        print("[Data] Partial real-CSV mode active (loaded available Kaggle CSV independently).")
    else:
        source_mode = "SYNTHETIC_BENCHMARK_OFFLINE"
        print("       (Re-run on Kaggle with starter CSVs attached to swap to official scores.)")

    model_a_art, model_a_rep = train_model_a(adopt_rows)
    model_b_art, model_b_rep = train_model_b(paw_X, paw_y)
    model_c_art, model_c_rep = train_model_c()
    model_a_rep["data_source"] = adopt_source
    model_b_rep["data_source"] = paw_source

    elapsed = round(time.time() - t0, 2)
    bundle = {
        "schema_version": "1.0.0",
        "model_bundle": "PawPulse Budget Engine",
        "data_source": source_mode,
        "adoption_data_source": adopt_source,
        "pawpularity_data_source": paw_source,
        "anti_bot_data_source": "SYNTHETIC_ENGAGEMENT_LOG",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "training_seconds": elapsed,
        "model_a_adoption": model_a_art,
        "model_b_pawpularity": model_b_art,
        "model_c_antibot": model_c_art,
        "validation_summary": {
            "adoption": model_a_rep,
            "pawpularity": model_b_rep,
            "antibot": model_c_rep,
        },
    }

    out_weights = WEB_MODELS_DIR / "pawpulse_weights.json"
    out_report = NOTEBOOK_DIR / "validation_report.json"

    with out_weights.open("w", encoding="utf-8") as f:
        json.dump(bundle, f, separators=(",", ":"), ensure_ascii=True)
    with out_report.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "data_source": source_mode,
                "adoption_data_source": adopt_source,
                "pawpularity_data_source": paw_source,
                "anti_bot_data_source": "SYNTHETIC_ENGAGEMENT_LOG",
                "training_seconds": elapsed,
                "weights_file_bytes": out_weights.stat().st_size,
                "adoption": model_a_rep,
                "pawpularity": model_b_rep,
                "antibot": model_c_rep,
            },
            f,
            indent=2,
            ensure_ascii=True,
        )

    size_kb = out_weights.stat().st_size / 1024.0
    print("\n=== SUMMARY ===")
    print(f"Source Mode : {source_mode}")
    print(f"Runtime     : {elapsed:.2f}s")
    print(f"Exported    : {out_weights} ({size_kb:.1f} KB — limit 200 KB)")
    print("\n[Model A — Adoption Urgency (Speed==4)]")
    for row in model_a_rep["comparisons"]:
        print(f"  {row['model']:<40s} AUC={row['roc_auc']:.4f} PR={row['pr_auc']:.4f} Brier={row['brier']:.4f} ECE={row['ece']:.4f} Top20%Lift={row['top20_lift']:.3f}x")
    print("\n[Model B — Pawpularity Uplift]")
    for row in model_b_rep["comparisons"]:
        print(f"  {row['model']:<40s} RMSE={row['rmse']:.4f} MAE={row['mae']:.4f} R2={row['r2']:.4f}")
    print("\n[Model C — Anti-Bot Guard (Synthetic Engagement)]")
    for row in model_c_rep["comparisons"]:
        print(f"  {row['model']:<40s} AUC={row['roc_auc']:.4f} F1={row['f1']:.4f} ViralFPR={row['viral_whatsapp_fpr']:.4f} SlowBotRec={row['slow_bot_recall']:.4f}")


if __name__ == "__main__":
    main()
