#!/usr/bin/env python3
"""
improve_stage_a.py  —  Three-pronged accuracy improvement pipeline

Technique 1: Threshold Optimization
  Find the F1-maximizing decision threshold on the validation set.
  Free improvement — no retraining needed.

Technique 2: Delta / Ratio Features
  Add 18 new features that capture HOW traffic is changing across time windows:
    ratio_2s_all_<feat>  = 2s-window / all-window  (ramp-up detector)
    ratio_10s_all_<feat> = 10s-window / all-window (trend detector)
  These are the most powerful DDoS features: attacks RAMP UP fast, benign is stable.
  Also adds 6 interaction features:
    byte_rate * H_src_ip   (high-rate concentrated-source = attack signature)
    byte_rate * zero_byte_frac
    pkt_rate  * frac_udp
  Total: 60 + 24 = 84 features per sample.

Technique 3: Stacked Ensemble (XGBoost + LightGBM)
  Train LightGBM on the same 84 features.
  Stack: blend XGBoost + LightGBM probabilities with learned weights.
  LightGBM uses leaf-wise growth and native GPU (if available).

Usage:
  python src/train/improve_stage_a.py \
    --features  data/features_cic \
    --stage-a   models/stage_a \
    --out-dir   models/stage_a_v2
"""
import argparse
import json
import os
import pickle
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    f1_score, roc_curve, precision_recall_curve,
)
import xgboost as xgb
import lightgbm as lgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Theme ──────────────────────────────────────────────────────────────────────
BG, PANEL, TEXT = "#0F1117", "#1A1D27", "#E0E0E0"
GRID = "#2A2D3D"
C_BEN, C_ATT = "#4FC3F7", "#EF5350"
plt.rcParams.update({
    "figure.dpi": 150, "font.family": "DejaVu Sans",
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": "#A0A0A0", "ytick.color": "#A0A0A0",
    "axes.edgecolor": "#3A3D4D", "grid.color": GRID, "grid.alpha": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
})

FEAT_PREFIX = "feat_"

# ── GPU detection ──────────────────────────────────────────────────────────────
def _gpu_ok() -> bool:
    try:
        import xgboost as _x, numpy as _n
        _x.train({"device":"cuda","tree_method":"hist","verbosity":0},
                 _x.DMatrix(_n.ones((10,2)), label=_n.zeros(10)), num_boost_round=1)
        return True
    except Exception:
        return False

GPU = _gpu_ok()
XGB_DEVICE = "cuda" if GPU else "cpu"
LGB_DEVICE = "gpu"  if GPU else "cpu"
print(f"[gpu] XGBoost device={XGB_DEVICE}  LightGBM device={LGB_DEVICE}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1  —  Load + build delta features
# ═══════════════════════════════════════════════════════════════════════════════
RATIO_PAIRS = [
    ("feat_2s",  "feat_all"),
    ("feat_10s", "feat_all"),
]
INTERACT_PAIRS = [
    ("feat_all_byte_rate",  "feat_all_H_src_ip",       "byte_rate_x_H_src"),
    ("feat_all_byte_rate",  "feat_all_zero_byte_frac",  "byte_rate_x_zero_frac"),
    ("feat_all_pkt_rate",   "feat_all_frac_udp",        "pkt_rate_x_frac_udp"),
    ("feat_all_byte_rate",  "feat_all_unique_src_ratio","byte_rate_x_src_unique"),
    ("feat_all_byte_cv",    "feat_all_byte_rate",       "byte_cv_x_rate"),
    ("feat_all_H_dst_port", "feat_all_pkt_rate",        "H_dst_x_pkt_rate"),
]

def add_delta_features(df: pd.DataFrame, feat_cols: list) -> tuple[pd.DataFrame, list]:
    """Add ratio and interaction features. Returns enriched df and new col list."""
    new_cols = []

    # --- Ratio features: 2s/all and 10s/all for volume + entropy features ---
    base_feats = ["byte_rate", "pkt_rate", "flow_rate", "avg_pkt_size",
                  "H_src_ip", "H_dst_port", "unique_src_ratio",
                  "ipt_mean", "byte_cv", "zero_byte_frac"]

    for short_pfx, long_pfx in RATIO_PAIRS:
        tag = f"{short_pfx.replace('feat_','')}_vs_{long_pfx.replace('feat_','')}"
        for bf in base_feats:
            sc = f"{short_pfx}_{bf}"
            lc = f"{long_pfx}_{bf}"
            if sc in df.columns and lc in df.columns:
                col = f"delta_{tag}_{bf}"
                df[col] = df[sc] / (df[lc].abs() + 1e-9)
                new_cols.append(col)

    # --- Interaction features ---
    for c1, c2, name in INTERACT_PAIRS:
        if c1 in df.columns and c2 in df.columns:
            col = f"interact_{name}"
            df[col] = df[c1] * df[c2]
            new_cols.append(col)

    print(f"[feat] Added {len(new_cols)} delta/interaction features → "
          f"total {len(feat_cols)+len(new_cols)} features")
    return df, feat_cols + new_cols


def load_data(feat_dir: Path, sample_frac: float = 1.0):
    files = sorted(feat_dir.glob("features_*.parquet"))
    if not files:
        print(f"[ERROR] No feature parquets in {feat_dir}"); sys.exit(1)
    print(f"[data] Loading {len(files)} parquet files ...")
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42)

    feat_cols = [c for c in df.columns if c.startswith(FEAT_PREFIX)]
    df, feat_cols = add_delta_features(df, feat_cols)

    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e6, 1e6)

    print(f"[data] {len(df):,} rows | {len(feat_cols)} features | "
          f"benign={int((y==0).sum()):,}  attack={int((y==1).sum()):,}")
    return X, y, feat_cols


def split_and_scale(X, y):
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.15/0.85, random_state=42, stratify=y_tv)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    X_te = scaler.transform(X_te)
    print(f"[split] train={len(X_tr):,}  val={len(X_va):,}  test={len(X_te):,}")
    return X_tr, X_va, X_te, y_tr, y_va, y_te, scaler


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2  —  Technique 1: Threshold optimisation (on val set)
# ═══════════════════════════════════════════════════════════════════════════════
def optimise_threshold(y_true, y_prob, metric="f1"):
    thresholds = np.linspace(0.1, 0.9, 161)
    scores = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        if metric == "f1":
            scores.append(f1_score(y_true, y_pred, zero_division=0))
        elif metric == "f1_macro":
            scores.append(f1_score(y_true, y_pred, average="macro", zero_division=0))
    best_idx = int(np.argmax(scores))
    best_t   = float(thresholds[best_idx])
    print(f"[threshold] Best {metric}={scores[best_idx]:.4f} at threshold={best_t:.3f}  "
          f"(default 0.5 gives {scores[np.argmin(np.abs(thresholds-0.5))]:.4f})")
    return best_t, thresholds, scores


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3  —  XGBoost with Optuna HPO (84 features)
# ═══════════════════════════════════════════════════════════════════════════════
def train_xgb_optuna(X_tr, y_tr, X_va, y_va, spw, n_trials, timeout, hpo_sample):
    n_sub = max(int(len(X_tr) * hpo_sample), 5000)

    def objective(trial):
        idx = np.random.RandomState(trial.number).choice(len(X_tr), n_sub, replace=False)
        Xs, ys = X_tr[idx], y_tr[idx]
        params = dict(
            n_estimators          = trial.suggest_int("n_estimators", 150, 700),
            max_depth             = trial.suggest_int("max_depth", 4, 10),
            learning_rate         = trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            subsample             = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree      = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            colsample_bylevel     = trial.suggest_float("colsample_bylevel", 0.4, 1.0),
            min_child_weight      = trial.suggest_int("min_child_weight", 1, 30),
            gamma                 = trial.suggest_float("gamma", 0.0, 3.0),
            reg_alpha             = trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            reg_lambda            = trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            max_delta_step        = trial.suggest_int("max_delta_step", 0, 5),
            grow_policy           = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"]),
            scale_pos_weight      = spw,
            tree_method           = "hist",
            device                = XGB_DEVICE,
            eval_metric           = "aucpr",
            early_stopping_rounds = 30,
            random_state          = 42,
            n_jobs                = -1,
            verbosity             = 0,
        )
        m = xgb.XGBClassifier(**params)
        m.fit(Xs, ys, eval_set=[(X_va, y_va)], verbose=False)
        score = average_precision_score(y_va, m.predict_proba(X_va)[:,1])
        trial.report(score, 0)
        if trial.should_prune(): raise optuna.TrialPruned()
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=10),
        pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=1, reduction_factor=3),
    )
    print(f"\n[XGB HPO] {n_trials} trials on {hpo_sample*100:.0f}% sub-sample ...")
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    best = study.best_params
    print(f"[XGB HPO] Best PR-AUC={study.best_value:.4f}  params={best}")

    # Final XGBoost on train+val
    X_full = np.vstack([X_tr, X_va]); y_full = np.concatenate([y_tr, y_va])
    bp = {**best, "n_estimators": int(best["n_estimators"]*1.1),
          "scale_pos_weight": spw, "tree_method": "hist", "device": XGB_DEVICE,
          "random_state": 42, "n_jobs": -1, "verbosity": 0}
    bp.pop("early_stopping_rounds", None)
    model_xgb = xgb.XGBClassifier(**bp)
    model_xgb.fit(X_full, y_full, verbose=False)
    print(f"[XGB] Final model trained on {len(X_full):,} samples")
    return model_xgb, study


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4  —  LightGBM with Optuna HPO
# ═══════════════════════════════════════════════════════════════════════════════
def train_lgb_optuna(X_tr, y_tr, X_va, y_va, spw, n_trials, timeout, hpo_sample):
    n_sub = max(int(len(X_tr) * hpo_sample), 5000)

    def objective(trial):
        idx = np.random.RandomState(trial.number + 999).choice(len(X_tr), n_sub, replace=False)
        Xs, ys = X_tr[idx], y_tr[idx]
        params = dict(
            n_estimators       = trial.suggest_int("n_estimators", 150, 700),
            num_leaves         = trial.suggest_int("num_leaves", 31, 255),
            max_depth          = trial.suggest_int("max_depth", -1, 12),
            learning_rate      = trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            subsample          = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree   = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            min_child_samples  = trial.suggest_int("min_child_samples", 10, 100),
            reg_alpha          = trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            reg_lambda         = trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            scale_pos_weight   = spw,
            boosting_type      = trial.suggest_categorical("boosting_type", ["gbdt", "dart"]),
            device_type        = LGB_DEVICE,
            random_state       = 42,
            n_jobs             = -1,
            verbosity          = -1,
        )
        cb = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)]
        m = lgb.LGBMClassifier(**params)
        m.fit(Xs, ys, eval_set=[(X_va, y_va)], callbacks=cb)
        score = average_precision_score(y_va, m.predict_proba(X_va)[:,1])
        trial.report(score, 0)
        if trial.should_prune(): raise optuna.TrialPruned()
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=123, multivariate=True, n_startup_trials=10),
        pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=1, reduction_factor=3),
    )
    print(f"\n[LGB HPO] {n_trials} trials on {hpo_sample*100:.0f}% sub-sample ...")
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    best = study.best_params
    print(f"[LGB HPO] Best PR-AUC={study.best_value:.4f}  params={best}")

    X_full = np.vstack([X_tr, X_va]); y_full = np.concatenate([y_tr, y_va])
    bp = {**best, "n_estimators": int(best["n_estimators"]*1.1),
          "scale_pos_weight": spw, "device_type": LGB_DEVICE,
          "random_state": 42, "n_jobs": -1, "verbosity": -1}
    model_lgb = lgb.LGBMClassifier(**bp)
    model_lgb.fit(X_full, y_full)
    print(f"[LGB] Final model trained on {len(X_full):,} samples")
    return model_lgb, study


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5  —  Optimised ensemble blend
# ═══════════════════════════════════════════════════════════════════════════════
def find_best_blend(y_va, prob_xgb, prob_lgb):
    """Grid search the best α s.t. final_prob = α*xgb + (1-α)*lgb"""
    best_score, best_alpha = 0.0, 0.5
    for alpha in np.linspace(0.0, 1.0, 21):
        blend = alpha * prob_xgb + (1 - alpha) * prob_lgb
        score = average_precision_score(y_va, blend)
        if score > best_score:
            best_score, best_alpha = score, alpha
    print(f"[ensemble] Best blend α={best_alpha:.2f}  "
          f"(XGB weight={best_alpha:.2f}, LGB weight={1-best_alpha:.2f})  "
          f"val PR-AUC={best_score:.4f}")
    return best_alpha


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation & plots
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_model(name, y_true, y_prob, threshold, out_dir: Path):
    y_pred = (y_prob >= threshold).astype(int)
    roc    = roc_auc_score(y_true, y_prob)
    pr     = average_precision_score(y_true, y_prob)
    f1     = f1_score(y_true, y_pred)
    f1mac  = f1_score(y_true, y_pred, average="macro")
    acc    = (y_pred == y_true).mean()

    print(f"\n{'='*60}")
    print(f"{name.upper()}  (threshold={threshold:.3f})")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred,
                                target_names=["Benign","Attack"]))
    print(f"  ROC-AUC  : {roc:.4f}")
    print(f"  PR-AUC   : {pr:.4f}")
    print(f"  F1-attack: {f1:.4f}")
    print(f"  F1-macro : {f1mac:.4f}")
    print(f"  Accuracy : {acc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign","Attack"],
                yticklabels=["Benign","Attack"],
                ax=ax, linewidths=0.5, linecolor=PANEL,
                cbar_kws={"shrink":0.8})
    ax.set_xlabel("Predicted", color=TEXT); ax.set_ylabel("Actual", color=TEXT)
    ax.set_title(f"{name}  acc={acc:.3f}  F1={f1:.3f}", color=TEXT)
    ax.tick_params(colors="#A0A0A0")
    plt.tight_layout()
    fname = name.lower().replace(" ", "_")
    plt.savefig(out_dir/f"cm_{fname}.png", bbox_inches="tight", facecolor=BG)
    plt.close()

    return {"roc_auc": roc, "pr_auc": pr, "f1_attack": f1,
            "f1_macro": f1mac, "accuracy": acc, "threshold": threshold,
            "classification_report": classification_report(
                y_true, y_pred, target_names=["Benign","Attack"], output_dict=True)}


def plot_roc_pr_comparison(results: dict, out_dir: Path):
    """Overlay ROC and PR curves for all models."""
    colours = [C_ATT, C_BEN, "#FFD54F", "#CE93D8"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax in axes: ax.set_facecolor(PANEL)

    for (name, data), col in zip(results.items(), colours):
        y_true, y_prob = data["y_true"], data["y_prob"]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        pre, rec, _ = precision_recall_curve(y_true, y_prob)
        roc = roc_auc_score(y_true, y_prob)
        pr  = average_precision_score(y_true, y_prob)
        axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{name} AUC={roc:.4f}")
        axes[1].plot(rec, pre, color=col, lw=2, label=f"{name} AP={pr:.4f}")

    axes[0].plot([0,1],[0,1], color="#555", linestyle="--", lw=1)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curves — Model Comparison", color=TEXT)
    axes[0].legend(labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID, fontsize=8)

    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curves — Model Comparison", color=TEXT)
    axes[1].legend(labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir/"roc_pr_comparison.png", bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[plot] Saved ROC/PR comparison")


def plot_threshold_curve(thresholds, scores, best_t, out_dir, metric="F1"):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_facecolor(PANEL)
    ax.plot(thresholds, scores, color=C_BEN, lw=2)
    ax.axvline(best_t, color=C_ATT, linestyle="--", lw=2,
               label=f"Best t={best_t:.3f}  {metric}={max(scores):.4f}")
    ax.axvline(0.5, color="#888", linestyle=":", lw=1, label="Default t=0.5")
    ax.fill_between(thresholds, scores, alpha=0.15, color=C_BEN)
    ax.set_xlabel("Decision Threshold"); ax.set_ylabel(metric)
    ax.set_title("Threshold Optimisation Curve (Ensemble, Val Set)", color=TEXT)
    ax.legend(labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir/"threshold_curve.png", bbox_inches="tight", facecolor=BG)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features",    required=True)
    ap.add_argument("--out-dir",     default="models/stage_a_v2")
    ap.add_argument("--n-trials",    type=int,   default=35,
                    help="Optuna trials per model (default 35)")
    ap.add_argument("--timeout",     type=int,   default=3600,
                    help="HPO timeout per model in seconds (default 3600)")
    ap.add_argument("--hpo-sample",  type=float, default=0.25,
                    help="Fraction of train for each HPO trial (default 0.25)")
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--fast",        action="store_true",
                    help="Skip HPO; use strong defaults for quick smoke test")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load + delta features ────────────────────────────────────────────
    X, y, feat_cols = load_data(Path(args.features), args.sample_frac)
    X_tr, X_va, X_te, y_tr, y_va, y_te, scaler = split_and_scale(X, y)

    n_ben = int((y_tr==0).sum()); n_att = int((y_tr==1).sum())
    spw   = round(n_ben / max(n_att,1), 4)
    print(f"[class] scale_pos_weight={spw:.2f}")

    with open(out_dir/"scaler.pkl","wb") as f: pickle.dump(scaler, f)

    # ── 2. Train XGBoost ────────────────────────────────────────────────────
    if args.fast:
        print("\n[fast] XGBoost with strong defaults ...")
        xgb_defaults = dict(
            n_estimators=500, max_depth=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.75, colsample_bylevel=0.75,
            min_child_weight=5, gamma=0.2, reg_alpha=0.1, reg_lambda=1.0,
            max_delta_step=1, grow_policy="lossguide",
            scale_pos_weight=spw, tree_method="hist", device=XGB_DEVICE,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        X_full = np.vstack([X_tr,X_va]); y_full=np.concatenate([y_tr,y_va])
        model_xgb = xgb.XGBClassifier(**xgb_defaults)
        model_xgb.fit(X_full, y_full, verbose=False)
        xgb_study = None

        print("[fast] LightGBM with strong defaults ...")
        lgb_defaults = dict(
            n_estimators=500, num_leaves=127, max_depth=8,
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.75,
            min_child_samples=30, reg_alpha=0.1, reg_lambda=1.0,
            boosting_type="gbdt", scale_pos_weight=spw,
            device_type=LGB_DEVICE, random_state=42, n_jobs=-1, verbosity=-1,
        )
        model_lgb = lgb.LGBMClassifier(**lgb_defaults)
        model_lgb.fit(X_full, y_full)
    else:
        model_xgb, xgb_study = train_xgb_optuna(
            X_tr, y_tr, X_va, y_va, spw,
            args.n_trials, args.timeout, args.hpo_sample)
        model_lgb, lgb_study = train_lgb_optuna(
            X_tr, y_tr, X_va, y_va, spw,
            args.n_trials, args.timeout, args.hpo_sample)
        if xgb_study:
            with open(out_dir/"xgb_study.pkl","wb") as f: pickle.dump(xgb_study, f)

    # ── 3. Ensemble blend weights ───────────────────────────────────────────
    va_xgb = model_xgb.predict_proba(X_va)[:,1]
    va_lgb = model_lgb.predict_proba(X_va)[:,1]
    alpha  = find_best_blend(y_va, va_xgb, va_lgb)

    # ── 4. Threshold optimisation on ensemble val probs ─────────────────────
    va_ens = alpha * va_xgb + (1-alpha) * va_lgb
    best_t, thresholds, scores = optimise_threshold(y_va, va_ens, metric="f1_macro")
    plot_threshold_curve(thresholds, scores, best_t, out_dir, metric="F1-macro")

    # ── 5. Evaluate all on test set ─────────────────────────────────────────
    te_xgb = model_xgb.predict_proba(X_te)[:,1]
    te_lgb = model_lgb.predict_proba(X_te)[:,1]
    te_ens = alpha * te_xgb + (1-alpha) * te_lgb

    roc_results = {}
    r_xgb = evaluate_model("XGBoost v2",  y_te, te_xgb, 0.5,    out_dir)
    r_lgb = evaluate_model("LightGBM",    y_te, te_lgb, 0.5,    out_dir)
    r_ens = evaluate_model("Ensemble",    y_te, te_ens, 0.5,    out_dir)
    r_opt = evaluate_model("Ensemble+OPT",y_te, te_ens, best_t, out_dir)

    roc_results = {
        "XGBoost v2":   {"y_true": y_te, "y_prob": te_xgb},
        "LightGBM":     {"y_true": y_te, "y_prob": te_lgb},
        "Ensemble+OPT": {"y_true": y_te, "y_prob": te_ens},
    }
    plot_roc_pr_comparison(roc_results, out_dir)

    # ── 6. Save everything ──────────────────────────────────────────────────
    with open(out_dir/"xgboost_v2.pkl","wb") as f:  pickle.dump(model_xgb, f)
    with open(out_dir/"lightgbm.pkl","wb") as f:    pickle.dump(model_lgb, f)

    meta = {
        "blend_alpha": alpha,
        "best_threshold": best_t,
        "feat_cols": feat_cols,
        "n_features": len(feat_cols),
        "xgb_test":  r_xgb,
        "lgb_test":  r_lgb,
        "ens_test":  r_ens,
        "opt_test":  r_opt,
    }
    # clean non-serialisable
    for k in meta:
        if isinstance(meta[k], dict):
            meta[k] = {kk: (float(vv) if isinstance(vv,(np.floating,np.integer)) else vv)
                       for kk,vv in meta[k].items() if kk != "classification_report"}
    meta["feat_cols"] = list(feat_cols)
    with open(out_dir/"ensemble_meta.json","w") as f: json.dump(meta, f, indent=2)

    print(f"\n[done] All outputs: {out_dir.resolve()}")
    for fp in sorted(out_dir.iterdir()):
        print(f"  {fp.name}")


if __name__ == "__main__":
    main()
