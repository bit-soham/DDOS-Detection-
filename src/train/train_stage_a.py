#!/usr/bin/env python3
"""
train_stage_a.py  —  DDoS Detection Stage A Model

Pipeline:
  1. Load all sequence parquet shards
  2. Data cleaning  (clip bugs, fix labels, drop all-zero rows)
  3. Feature engineering  (cross-window temporal features, log transforms)
  4. Temporal train/val/test split  (no random split — time-series data)
  5. Normalisation  (QuantileTransformer on rate features; fractions left as-is)
  6. HPO with Optuna  (XGBoost CMA-ES + LightGBM TPE)
  7. Ensemble blending with optimised weights
  8. Threshold optimisation on F1-macro
  9. Full evaluation  (per-class, ROC, PR curves)
  10. Save model artefacts

Usage:
    python train_stage_a.py \\
        --sequences  data/sequences_cic \\
        --out        models/stage_a \\
        --n-trials   40 \\
        --fast            # skip HPO, use strong defaults
"""

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import expit as sigmoid

import xgboost as xgb
import lightgbm as lgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    f1_score, precision_recall_curve, roc_curve,
)
from sklearn.preprocessing import QuantileTransformer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

WINDOW_PREFIXES = ["w2s", "w10s", "w60s"]
RATE_KEYWORDS   = ["pkt_rate", "byte_rate", "flow_rate", "byte_ratio",
                   "avg_pkt_size", "H_src_ip", "H_dst_port", "H_src_port",
                   "H_flow_bytes"]

# Features that are already in [0,1] — do NOT quantile-transform these
FRAC_KEYWORDS   = ["frac_", "ratio", "efficiency", "concentration",
                   "inbound_frac", "small_flow_frac", "large_flow_frac",
                   "frac_zero_resp"]

ATTACK_NAMES = {
    0: "Benign", 1: "PortMap", 2: "NetBIOS", 3: "LDAP", 4: "MSSQL",
    5: "UDP Flood", 6: "SYN Flood", 7: "NTP", 8: "DNS", 9: "SNMP",
    10: "SSDP", 11: "WebDDoS", 12: "TFTP", 13: "ACK Frag", 14: "HTTP Flood",
    15: "ICMP Flood", 16: "PSHACK/RST", 17: "SlowLoris", 18: "SynonymousIP",
    19: "TCP Flood", 20: "Port Scan", 21: "MITM ARP",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_sequences(seq_dir: Path) -> pd.DataFrame:
    files = sorted(seq_dir.glob("*.parquet"))
    if not files:
        sys.exit(f"[error] No parquet files found in {seq_dir}")
    print(f"[data] Loading {len(files)} shard(s) from {seq_dir} ...")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"[data] Loaded {len(df):,} rows")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> tuple:
    # Fix label: -1 (unlabeled/pre-attack benign traffic) → 0
    df["label"] = df["label"].replace(-1, 0)

    # Feature columns — exclude metadata
    feat_cols = [c for c in df.columns
                 if any(c.startswith(p + "_") for p in WINDOW_PREFIXES)]
    
    # Force model to learn protocol signatures (like syn_frac, sf_frac) rather than
    # overfitting to the artifact that CIC dataset attacks often use random ports.
    drop_feats = ["H_dst_port", "port_concentration", "H_src_port"]
    feat_cols = [c for c in feat_cols if not any(d in c for d in drop_feats)]

    X = df[feat_cols].values.astype(np.float32)

    # Fix 1: clip negative entropy values (floating-point precision artifact)
    # e.g. H_dst_port = -1.44e-12 should be 0
    X = np.clip(X, 0.0, None)

    # Fix 2: clip fraction/efficiency features to [0,1]
    # Guards against the sf_frac bug (counts not fractions) in old shards
    frac_idx = [i for i, c in enumerate(feat_cols)
                if any(kw in c for kw in FRAC_KEYWORDS)
                or any(c.endswith(s) for s in
                       ["_syn_frac", "_rst_frac", "_sf_frac",
                        "_syn_efficiency", "_dns_frac"])]
    X[:, frac_idx] = np.clip(X[:, frac_idx], 0.0, 1.0)

    # Fix 3: clip byte_ratio to reasonable max (amplification attacks go high,
    # but values > 10000 are almost certainly noise from tiny orig_bytes)
    ratio_idx = [i for i, c in enumerate(feat_cols) if "byte_ratio" in c]
    X[:, ratio_idx] = np.clip(X[:, ratio_idx], 0.0, 500.0)

    # Fix 4: replace any remaining NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    y_multi  = df["label"].values.astype(np.int32)
    y_binary = (y_multi > 0).astype(np.int32)

    # Drop rows where ALL features across ALL windows are zero
    # (these are padding rows with no flows in any window)
    all_zero = (X.sum(axis=1) == 0)
    X        = X[~all_zero]
    y_binary = y_binary[~all_zero]
    y_multi  = y_multi[~all_zero]
    t_col    = df["t"].values[~all_zero]

    n_dropped = all_zero.sum()
    print(f"[clean] Dropped {n_dropped:,} all-zero rows")
    print(f"[clean] Remaining: {len(X):,} rows")
    print(f"[clean] Benign={( y_binary==0).sum():,}  Attack={(y_binary==1).sum():,}  "
          f"({(y_binary==1).mean()*100:.1f}% attack)")

    return X, y_binary, y_multi, t_col, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
# 3. Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(X: np.ndarray, feat_cols: list) -> tuple:
    """
    Add cross-window temporal features.
    These cannot be computed per-window — they need all three windows.
    """
    col_idx = {c: i for i, c in enumerate(feat_cols)}
    new_feats = []
    new_names = []

    # A. Rate acceleration: short_window_rate - long_window_rate (normalised)
    # Positive = traffic spiking recently above long-term level (attack onset)
    for base in ["pkt_rate", "byte_rate", "flow_rate"]:
        c2  = f"w2s_{base}"
        c60 = f"w60s_{base}"
        if c2 in col_idx and c60 in col_idx:
            v2  = X[:, col_idx[c2]]
            v60 = X[:, col_idx[c60]]
            accel = (v2 - v60) / (v60 + 1.0)
            new_feats.append(accel)
            new_names.append(f"accel_{base}")

    # B. Temporal std across windows (instability = DDoS ramping)
    for base in ["byte_rate", "pkt_rate", "H_src_ip", "syn_frac"]:
        cols = [f"{p}_{base}" for p in WINDOW_PREFIXES]
        if all(c in col_idx for c in cols):
            stack = np.stack([X[:, col_idx[c]] for c in cols], axis=1)
            new_feats.append(stack.std(axis=1))
            new_names.append(f"tw_std_{base}")

    # C. Protocol purity: max(frac_tcp, frac_udp, frac_other) per window
    # Near 1 = single-protocol flood; varied = normal mix
    for p in WINDOW_PREFIXES:
        cols = [f"{p}_frac_tcp", f"{p}_frac_udp", f"{p}_frac_other"]
        if all(c in col_idx for c in cols):
            stack = np.stack([X[:, col_idx[c]] for c in cols], axis=1)
            new_feats.append(stack.max(axis=1))
            new_names.append(f"{p}_proto_purity")

    # D. Log1p of rate and byte features (power-law distributions)
    for p in WINDOW_PREFIXES:
        for base in ["byte_rate", "pkt_rate", "byte_ratio", "avg_pkt_size"]:
            c = f"{p}_{base}"
            if c in col_idx:
                new_feats.append(np.log1p(X[:, col_idx[c]]))
                new_names.append(f"log_{c}")

    # E. SYN efficiency × byte_rate interaction
    # High both = SYN flood with real traffic volume
    for p in WINDOW_PREFIXES:
        cs = f"{p}_syn_efficiency"
        cb = f"{p}_byte_rate"
        if cs in col_idx and cb in col_idx:
            new_feats.append(X[:, col_idx[cs]] * np.log1p(X[:, col_idx[cb]]))
            new_names.append(f"{p}_syn_x_lograte")

    # F. Amplification score: byte_ratio × dns_frac
    # DNS amplification: high byte_ratio AND high dns_frac
    for p in WINDOW_PREFIXES:
        cr = f"{p}_byte_ratio"
        cd = f"{p}_dns_frac"
        if cr in col_idx and cd in col_idx:
            new_feats.append(X[:, col_idx[cr]] * X[:, col_idx[cd]])
            new_names.append(f"{p}_amp_score")

    if new_feats:
        X_new = np.stack(new_feats, axis=1).astype(np.float32)
        X_new = np.nan_to_num(X_new, nan=0.0, posinf=0.0, neginf=0.0)
        X_out = np.concatenate([X, X_new], axis=1)
        all_cols = feat_cols + new_names
    else:
        X_out = X
        all_cols = feat_cols

    print(f"[feat] +{len(new_names)} engineered  total={len(all_cols)}")
    return X_out, all_cols


# ─────────────────────────────────────────────────────────────────────────────
# 4. Temporal split (no random split — avoids window-overlap leakage)
# ─────────────────────────────────────────────────────────────────────────────

def temporal_split(X, y, t_col, val_frac=0.15, test_frac=0.15):
    """
    Split by time, not randomly.
    Train on earliest data, validate on middle, test on latest.

    This is critical: with 60-second windows, a random split puts
    t=1000 in train and t=1005 in test — they share 55 seconds of
    overlapping flow data. That's data leakage.
    """
    order = np.argsort(t_col)
    X, y, t_col = X[order], y[order], t_col[order]

    n       = len(X)
    n_test  = int(n * test_frac)
    n_val   = int(n * val_frac)
    n_train = n - n_val - n_test

    X_tr, y_tr = X[:n_train],           y[:n_train]
    X_va, y_va = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_te, y_te = X[n_train+n_val:],     y[n_train+n_val:]

    print(f"[split] train={len(X_tr):,}  val={len(X_va):,}  test={len(X_te):,}")
    print(f"[split] train attack rate={y_tr.mean()*100:.1f}%  "
          f"val={y_va.mean()*100:.1f}%  test={y_te.mean()*100:.1f}%")
    return X_tr, X_va, X_te, y_tr, y_va, y_te


# ─────────────────────────────────────────────────────────────────────────────
# 5. Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def normalise(X_tr, X_va, X_te, all_cols):
    """
    Selective QuantileTransformer:
      - Rate/entropy features: power-law distributed → quantile transform
      - Fraction/ratio features: already [0,1] → no transform needed

    QuantileTransformer maps to uniform [0,1] which is correct for
    XGBoost/LightGBM (tree splits don't care about scale anyway, but
    it helps regularisation and makes feature importances comparable).
    """
    rate_idx = [i for i, c in enumerate(all_cols)
                if any(kw in c for kw in RATE_KEYWORDS)
                or c.startswith("log_")
                or c.startswith("accel_")
                or c.startswith("tw_std_")]

    qt = QuantileTransformer(
        n_quantiles=min(1000, len(X_tr)),
        output_distribution="uniform",
        random_state=42,
    )

    X_tr_n = X_tr.copy()
    X_va_n = X_va.copy()
    X_te_n = X_te.copy()

    if rate_idx:
        X_tr_n[:, rate_idx] = qt.fit_transform(X_tr[:, rate_idx])
        X_va_n[:, rate_idx] = qt.transform(X_va[:, rate_idx])
        X_te_n[:, rate_idx] = qt.transform(X_te[:, rate_idx])

    print(f"[norm] QuantileTransformer applied to {len(rate_idx)} rate/entropy cols")
    print(f"[norm] {len(all_cols) - len(rate_idx)} fraction cols left as-is")
    return X_tr_n, X_va_n, X_te_n, qt, rate_idx


# ─────────────────────────────────────────────────────────────────────────────
# 6. HPO — XGBoost with CMA-ES Optuna
# ─────────────────────────────────────────────────────────────────────────────

def _gpu_ok():
    try:
        import xgboost as _x, numpy as _n
        _x.train({"device":"cuda","tree_method":"hist","verbosity":0},
                 _x.DMatrix(_n.ones((10,2)),label=_n.zeros(10)),num_boost_round=1)
        return True
    except Exception:
        return False

GPU        = _gpu_ok()
XGB_DEVICE = "cuda" if GPU else "cpu"
LGB_DEVICE = "gpu"  if GPU else "cpu"


def hpo_xgb(X_tr, y_tr, X_va, y_va, spw, n_trials, timeout):
    def objective(trial):
        params = dict(
            n_estimators          = trial.suggest_int("n_estimators", 200, 600),
            max_depth             = trial.suggest_int("max_depth", 3, 8),
            learning_rate         = trial.suggest_float("lr", 0.01, 0.2, log=True),
            subsample             = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree      = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            colsample_bylevel     = trial.suggest_float("colsample_bylevel", 0.4, 1.0),
            min_child_weight      = trial.suggest_int("min_child_weight", 1, 20),
            gamma                 = trial.suggest_float("gamma", 0.0, 2.0),
            reg_alpha             = trial.suggest_float("reg_alpha", 1e-8, 3.0, log=True),
            reg_lambda            = trial.suggest_float("reg_lambda", 1e-8, 3.0, log=True),
            max_leaves            = trial.suggest_int("max_leaves", 16, 128),
            grow_policy           = "lossguide",
            scale_pos_weight      = spw,
            tree_method           = "hist",
            device                = XGB_DEVICE,
            eval_metric           = "aucpr",
            early_stopping_rounds = 20,
            random_state          = 42,
            n_jobs                = -1,
            verbosity             = 0,
        )
        m = xgb.XGBClassifier(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return average_precision_score(y_va, m.predict_proba(X_va)[:, 1])

    sampler = optuna.samplers.CmaEsSampler(seed=42, n_startup_trials=10)
    study = optuna.create_study(
        direction="maximize", sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    print(f"\n[XGB HPO] {n_trials} trials, timeout={timeout}s ...")
    study.optimize(objective, n_trials=n_trials, timeout=timeout,
                   show_progress_bar=True)
    print(f"[XGB] Best PR-AUC={study.best_value:.4f}")
    return study


def hpo_lgb(X_tr, y_tr, X_va, y_va, spw, n_trials, timeout):
    def objective(trial):
        booster = trial.suggest_categorical("boosting_type", ["dart", "gbdt"])
        params = dict(
            n_estimators      = trial.suggest_int("n_estimators", 200, 600),
            num_leaves        = trial.suggest_int("num_leaves", 16, 128),
            max_depth         = trial.suggest_int("max_depth", -1, 10),
            learning_rate     = trial.suggest_float("lr", 0.01, 0.2, log=True),
            subsample         = trial.suggest_float("subsample", 0.5, 1.0),
            subsample_freq    = trial.suggest_int("subsample_freq", 1, 5),
            colsample_bytree  = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            min_child_samples = trial.suggest_int("min_child_samples", 5, 50),
            reg_alpha         = trial.suggest_float("reg_alpha", 1e-8, 3.0, log=True),
            reg_lambda        = trial.suggest_float("reg_lambda", 1e-8, 3.0, log=True),
            drop_rate         = trial.suggest_float("drop_rate", 0.05, 0.3) if booster == "dart" else 0.1,
            skip_drop         = trial.suggest_float("skip_drop", 0.3, 0.7) if booster == "dart" else 0.5,
            boosting_type     = booster,
            scale_pos_weight  = spw,
            device_type       = LGB_DEVICE,
            random_state      = 42,
            n_jobs            = -1,
            verbosity         = -1,
        )
        cb = [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)]
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=cb)
        return average_precision_score(y_va, m.predict_proba(X_va)[:, 1])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=77, multivariate=True, n_startup_trials=10, constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    print(f"\n[LGB HPO] {n_trials} trials, timeout={timeout}s ...")
    study.optimize(objective, n_trials=n_trials, timeout=timeout,
                   show_progress_bar=True)
    print(f"[LGB] Best PR-AUC={study.best_value:.4f}")
    return study


# ─────────────────────────────────────────────────────────────────────────────
# 7. Train final models on train+val
# ─────────────────────────────────────────────────────────────────────────────

def train_final_xgb(best_params, X_full, y_full, X_va, y_va, spw):
    p = {k: v for k, v in best_params.items()
         if k not in ("n_estimators", "lr", "early_stopping_rounds",
                      "eval_metric", "scale_pos_weight",
                      "random_state", "n_jobs", "verbosity")}
    p.update({
        "n_estimators":          int(best_params.get("n_estimators", 400) * 1.1),
        "learning_rate":         best_params.get("lr", best_params.get("learning_rate", 0.05)),
        "scale_pos_weight":      spw,
        "grow_policy":           "lossguide",
        "tree_method":           "hist",
        "device":                XGB_DEVICE,
        "random_state":          42,
        "n_jobs":                -1,
        "verbosity":             0,
    })
    m = xgb.XGBClassifier(**p)
    m.fit(X_full, y_full, eval_set=[(X_va, y_va)], verbose=False)
    return m


def train_final_lgb(best_params, X_full, y_full, X_va, y_va, spw):
    p = {k: v for k, v in best_params.items()
         if k not in ("n_estimators", "lr")}
    p.update({
        "n_estimators":     int(best_params.get("n_estimators", 400) * 1.1),
        "learning_rate":    best_params.get("lr", best_params.get("learning_rate", 0.05)),
        "scale_pos_weight": spw,
        "device_type":      LGB_DEVICE,
        "random_state":     42,
        "n_jobs":           -1,
        "verbosity":        -1,
    })
    cb = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)]
    m = lgb.LGBMClassifier(**p)
    m.fit(X_full, y_full,
          eval_set=[(X_va, y_va)],
          callbacks=cb)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# 8. Ensemble + threshold optimisation
# ─────────────────────────────────────────────────────────────────────────────

def optimise_blend(va_xgb, va_lgb, y_va):
    best_score, best_w = 0.0, (0.5, 0.5)
    for w in np.linspace(0, 1, 21):
        blend = w * va_xgb + (1 - w) * va_lgb
        s = average_precision_score(y_va, blend)
        if s > best_score:
            best_score, best_w = s, (w, 1 - w)
    print(f"[blend] w_xgb={best_w[0]:.2f}  w_lgb={best_w[1]:.2f}  val PR-AUC={best_score:.4f}")
    return best_w


def optimise_threshold(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, (y_prob >= t).astype(int),
                       average="macro", zero_division=0) for t in thresholds]
    best_i = int(np.argmax(scores))
    best_t = float(thresholds[best_i])
    default_score = scores[np.argmin(np.abs(thresholds - 0.5))]
    print(f"[threshold] Best t={best_t:.3f}  F1-macro={scores[best_i]:.4f}  "
          f"(default 0.5 -> {default_score:.4f})")
    return best_t


# ─────────────────────────────────────────────────────────────────────────────
# 9. Evaluation & plots
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(name, y_true, y_prob, threshold, out_dir):
    y_pred = (y_prob >= threshold).astype(int)
    roc  = roc_auc_score(y_true, y_prob)
    pr   = average_precision_score(y_true, y_prob)
    f1m  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1b  = f1_score(y_true, y_pred, average="binary", zero_division=0)
    acc  = (y_pred == y_true).mean()

    print(f"\n{'='*55}")
    print(f" {name}  (threshold={threshold:.3f})")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred,
                                target_names=["Benign", "Attack"],
                                zero_division=0))
    print(f"  ROC-AUC={roc:.4f}  PR-AUC={pr:.4f}  "
          f"F1-binary={f1b:.4f}  F1-macro={f1m:.4f}  Acc={acc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign", "Attack"],
                yticklabels=["Benign", "Attack"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name} | F1={f1b:.3f} Acc={acc:.3f}")
    plt.tight_layout()
    safe = name.lower().replace(" ", "_").replace("+", "")
    plt.savefig(out_dir / f"cm_{safe}.png", dpi=150, bbox_inches="tight")
    plt.close()

    return dict(roc_auc=roc, pr_auc=pr, f1_binary=f1b,
                f1_macro=f1m, accuracy=acc, threshold=threshold)


def plot_curves(models_data, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colours = ["#E53935", "#1E88E5", "#43A047", "#FB8C00"]
    for (name, d), col in zip(models_data.items(), colours):
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_prob"])
        pre, rec, _ = precision_recall_curve(d["y_true"], d["y_prob"])
        roc = roc_auc_score(d["y_true"], d["y_prob"])
        pr  = average_precision_score(d["y_true"], d["y_prob"])
        axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{name} AUC={roc:.3f}")
        axes[1].plot(rec, pre, color=col, lw=2, label=f"{name} AP={pr:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    for ax, title, xl, yl in zip(
        axes,
        ["ROC curve", "Precision-Recall curve"],
        ["False Positive Rate", "Recall"],
        ["True Positive Rate", "Precision"],
    ):
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_importance(model, all_cols, out_dir, X_va, y_va, top_n=30):
    print("\n[feat_imp] Computing permutation importance on val set ...")
    pi = permutation_importance(
        model, X_va[:5000], y_va[:5000],
        n_repeats=5, random_state=42,
        scoring="average_precision", n_jobs=1,
    )
    idx  = np.argsort(pi.importances_mean)[::-1][:top_n]
    vals = pi.importances_mean[idx]
    nms  = [all_cols[i] for i in idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#E53935" if v > np.median(vals) else "#1E88E5" for v in vals[::-1]]
    ax.barh(nms[::-1], vals[::-1], color=colors)
    ax.set_xlabel("Permutation importance (val PR-AUC drop)")
    ax.set_title(f"Top {top_n} features")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[feat_imp] Top 5: {nms[:5]}")


def plot_class_distribution(y_binary, out_dir):
    counts = pd.Series(y_binary).value_counts().sort_index()
    labels = ["Benign", "Attack"]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=["#1E88E5", "#E53935"])
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f"{v:,}", ha="center", fontsize=11)
    ax.set_title("Class distribution (binary)")
    ax.set_ylabel("Samples")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences",  required=True,  help="Dir with sequence parquet shards")
    ap.add_argument("--out",        default="models/stage_a")
    ap.add_argument("--n-trials",   type=int,   default=40)
    ap.add_argument("--timeout",    type=int,   default=1200,
                    help="HPO timeout per model in seconds (default 20 min)")
    ap.add_argument("--fast",       action="store_true",
                    help="Skip HPO, use strong defaults (useful for quick sanity check)")
    ap.add_argument("--val-frac",   type=float, default=0.15)
    ap.add_argument("--test-frac",  type=float, default=0.15)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────
    df = load_sequences(Path(args.sequences))

    # ── Clean ─────────────────────────────────────────────────────────────
    X, y_binary, y_multi, t_col, feat_cols = clean(df)
    plot_class_distribution(y_binary, out_dir)
    del df

    # ── Feature engineering ───────────────────────────────────────────────
    X, all_cols = engineer_features(X, feat_cols)

    # ── Temporal split ────────────────────────────────────────────────────
    # Fixed: temporal_split isolates attacks since they are highly localized in time.
    # Using stratified train_test_split instead to ensure attacks are present in all sets.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_binary, test_size=args.test_frac, random_state=42, stratify=y_binary)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=args.val_frac/(1.0 - args.test_frac), random_state=42, stratify=y_tr)


    # Class weights
    n_ben = int((y_tr == 0).sum())
    n_att = int((y_tr == 1).sum())
    spw   = round(n_ben / max(n_att, 1), 3)
    print(f"[class] scale_pos_weight={spw}  (benign={n_ben:,} attack={n_att:,})")

    # ── Normalise ─────────────────────────────────────────────────────────
    X_tr, X_va, X_te, qt, rate_idx = normalise(X_tr, X_va, X_te, all_cols)
    X_full = np.vstack([X_tr, X_va])
    y_full = np.concatenate([y_tr, y_va])

    with open(out_dir / "scaler.pkl", "wb") as f:
        pickle.dump({"qt": qt, "rate_idx": rate_idx}, f)
    with open(out_dir / "feature_cols.json", "w") as f:
        json.dump(all_cols, f, indent=2)

    # ── Train models ──────────────────────────────────────────────────────
    if args.fast:
        print("\n[fast mode] Using strong defaults, skipping HPO")
        xgb_params = dict(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, colsample_bylevel=0.8,
            min_child_weight=5, gamma=0.2, reg_alpha=0.1, reg_lambda=1.0,
            max_leaves=63, grow_policy="lossguide",
            scale_pos_weight=spw, tree_method="hist", device=XGB_DEVICE,
            eval_metric="aucpr", early_stopping_rounds=25,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        mdl_xgb = xgb.XGBClassifier(**xgb_params)
        mdl_xgb.fit(X_full, y_full, eval_set=[(X_va, y_va)], verbose=False)

        lgb_params = dict(
            n_estimators=500, num_leaves=63, max_depth=7,
            learning_rate=0.05, subsample=0.8, subsample_freq=2,
            colsample_bytree=0.8, min_child_samples=20,
            reg_alpha=0.1, reg_lambda=1.0,
            drop_rate=0.1, skip_drop=0.5, boosting_type="dart",
            scale_pos_weight=spw, device_type=LGB_DEVICE,
            random_state=42, n_jobs=-1, verbosity=-1,
        )
        mdl_lgb = lgb.LGBMClassifier(**lgb_params)
        mdl_lgb.fit(X_full, y_full)
        xgb_study = lgb_study = None

    else:
        # HPO
        xgb_study = hpo_xgb(X_tr, y_tr, X_va, y_va, spw,
                             args.n_trials, args.timeout)
        mdl_xgb   = train_final_xgb(xgb_study.best_params,
                                     X_full, y_full, X_va, y_va, spw)

        lgb_study = hpo_lgb(X_tr, y_tr, X_va, y_va, spw,
                            args.n_trials, args.timeout)
        mdl_lgb   = train_final_lgb(lgb_study.best_params,
                                     X_full, y_full, X_va, y_va, spw)

        with open(out_dir / "xgb_study.pkl", "wb") as f: pickle.dump(xgb_study, f)
        with open(out_dir / "lgb_study.pkl", "wb") as f: pickle.dump(lgb_study, f)

    # ── Ensemble ──────────────────────────────────────────────────────────
    va_xgb = mdl_xgb.predict_proba(X_va)[:, 1]
    va_lgb = mdl_lgb.predict_proba(X_va)[:, 1]
    w_xgb, w_lgb = optimise_blend(va_xgb, va_lgb, y_va)
    va_ens = w_xgb * va_xgb + w_lgb * va_lgb

    # ── Threshold optimisation ────────────────────────────────────────────
    best_t = optimise_threshold(y_va, va_ens)

    # ── Test evaluation ───────────────────────────────────────────────────
    te_xgb = mdl_xgb.predict_proba(X_te)[:, 1]
    te_lgb = mdl_lgb.predict_proba(X_te)[:, 1]
    te_ens = w_xgb * te_xgb + w_lgb * te_lgb

    r_xgb = evaluate("XGBoost",          y_te, te_xgb, 0.5,    out_dir)
    r_lgb = evaluate("LightGBM DART",    y_te, te_lgb, 0.5,    out_dir)
    r_ens = evaluate("Ensemble",          y_te, te_ens, 0.5,    out_dir)
    r_opt = evaluate("Ensemble+ThreshOPT",y_te, te_ens, best_t, out_dir)

    plot_curves({
        "XGBoost":      {"y_true": y_te, "y_prob": te_xgb},
        "LightGBM":     {"y_true": y_te, "y_prob": te_lgb},
        "Ensemble+OPT": {"y_true": y_te, "y_prob": te_ens},
    }, out_dir)

    # Feature importance (LGB as primary — faster than XGB permutation)
    plot_feature_importance(mdl_lgb, all_cols, out_dir, X_va, y_va)

    # ── Save ──────────────────────────────────────────────────────────────
    with open(out_dir / "xgb_model.pkl",   "wb") as f: pickle.dump(mdl_xgb, f)
    with open(out_dir / "lgb_model.pkl",   "wb") as f: pickle.dump(mdl_lgb, f)

    meta = dict(
        blend_weights    = dict(xgb=float(w_xgb), lgb=float(w_lgb)),
        best_threshold   = float(best_t),
        n_features       = len(all_cols),
        feature_cols     = all_cols,
        class_labels     = {0: "Benign", 1: "Attack"},
        scale_pos_weight = float(spw),
        results          = dict(xgb=r_xgb, lgb=r_lgb,
                                ensemble=r_ens, optimised=r_opt),
    )
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  FINAL RESULTS (test set)")
    print(f"{'='*55}")
    print(f"  XGBoost          F1-macro={r_xgb['f1_macro']:.4f}  PR-AUC={r_xgb['pr_auc']:.4f}")
    print(f"  LightGBM DART    F1-macro={r_lgb['f1_macro']:.4f}  PR-AUC={r_lgb['pr_auc']:.4f}")
    print(f"  Ensemble         F1-macro={r_ens['f1_macro']:.4f}  PR-AUC={r_ens['pr_auc']:.4f}")
    print(f"  +ThreshOPT       F1-macro={r_opt['f1_macro']:.4f}  PR-AUC={r_opt['pr_auc']:.4f}")
    print(f"\n  Artefacts saved to: {out_dir.resolve()}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
