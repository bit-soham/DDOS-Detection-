#!/usr/bin/env python3
"""
train_v3_advanced.py  — Research-grade pipeline (fixed)

Advanced techniques:

FEATURE ENGINEERING
  1. Cross-window temporal std — std([2s, 10s, all]) per feature.
     DDoS ramps up fast; benign is temporally stable.
  2. HHI concentration proxy — source IP concentration index.
  3. QuantileTransformer — correct normaliser for power-law network traffic.
  4. Log1p of rate features.
  5. Interaction features (domain-knowledge products).
  6. Cross-window acceleration (rate_all - rate_2s).

MODEL
  7.  XGBoost + CMA-ES sampler (Optuna) — models covariance between HPO params.
  8.  LightGBM DART — tree dropout regularisation (Rashmi & Gilad-Bachrach 2015).
  9.  Correct Focal Loss objective (product-rule derivation, secondary model).
  10. Successive Halving pruner — kills bad HPO trials early.
  11. Optimised ensemble blend (α grid search on val PR-AUC).
  12. Threshold optimisation (F1-macro maximisation on val set).

Usage:
  python src/train/train_v3_advanced.py \
    --features data/features_cic --out-dir models/stage_a_v3 \
    --n-trials 40 --timeout 3600 --hpo-sample 0.25
"""
import argparse, json, os, pickle, sys, warnings, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.special import expit as sigmoid

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from sklearn.inspection import permutation_importance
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
BG,PANEL,TEXT,GRID = "#0F1117","#1A1D27","#E0E0E0","#2A2D3D"
C_BEN,C_ATT = "#4FC3F7","#EF5350"
plt.rcParams.update({
    "figure.dpi":150,"font.family":"DejaVu Sans",
    "figure.facecolor":BG,"axes.facecolor":PANEL,
    "text.color":TEXT,"axes.labelcolor":TEXT,
    "xtick.color":"#A0A0A0","ytick.color":"#A0A0A0",
    "axes.edgecolor":"#3A3D4D","grid.color":GRID,"grid.alpha":0.5,
    "axes.spines.top":False,"axes.spines.right":False,
})
FEAT_PREFIX = "feat_"

# ── GPU probe ──────────────────────────────────────────────────────────────────
def _gpu_ok():
    try:
        import xgboost as _x, numpy as _n
        _x.train({"device":"cuda","tree_method":"hist","verbosity":0},
                 _x.DMatrix(_n.ones((10,2)),label=_n.zeros(10)),num_boost_round=1)
        return True
    except Exception: return False

GPU        = _gpu_ok()
XGB_DEVICE = "cuda" if GPU else "cpu"
LGB_DEVICE = "gpu"  if GPU else "cpu"
print(f"[gpu] XGB={XGB_DEVICE}  LGB={LGB_DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# Feature engineering
# ═══════════════════════════════════════════════════════════════════════════════
BASE_FEAT_NAMES = [
    "byte_rate","pkt_rate","flow_rate","avg_pkt_size","byte_cv",
    "frac_tcp","frac_udp","frac_icmp","frac_other",
    "dns_frac","high_port_frac","well_known_frac","zero_byte_frac",
    "H_src_ip","H_dst_port","unique_src_ratio",
    "ipt_mean","ipt_std","pkt_cv","H_pkt_size",
]
RATE_FEATS = ["byte_rate","pkt_rate","flow_rate","avg_pkt_size","byte_cv"]
SCALES     = ["2s","10s","all"]


def build_advanced_features(df: pd.DataFrame, base_feat_cols: list) -> tuple:
    new_cols = []

    # 1. Cross-window temporal std (DDoS ramps up fast → high variance)
    for fn in BASE_FEAT_NAMES:
        cols = [f"feat_{s}_{fn}" for s in SCALES if f"feat_{s}_{fn}" in df.columns]
        if len(cols) >= 2:
            col = f"tw_std_{fn}"
            df[col] = df[cols].std(axis=1)
            new_cols.append(col)

    # 2. Cross-window acceleration (all - 2s): positive = sustained; spike = burst
    for fn in RATE_FEATS:
        c2 = f"feat_2s_{fn}"; ca = f"feat_all_{fn}"
        if c2 in df.columns and ca in df.columns:
            col = f"tw_accel_{fn}"
            df[col] = df[ca] - df[c2]
            new_cols.append(col)

    # 3. HHI concentration proxy (high when entropy LOW and diversity LOW)
    for s in SCALES:
        hc = f"feat_{s}_H_src_ip"; uc = f"feat_{s}_unique_src_ratio"
        if hc in df.columns and uc in df.columns:
            col = f"hhi_proxy_{s}"
            h_norm = 1.0 - df[hc] / (np.log2(64) + 1e-9)
            df[col] = h_norm * (1.0 - df[uc])
            new_cols.append(col)

    # 4. Interaction features (domain-knowledge products)
    pairs = [
        ("feat_all_byte_rate",  "feat_all_H_src_ip",        "rate_x_conc"),
        ("feat_all_byte_rate",  "feat_all_zero_byte_frac",   "rate_x_zero"),
        ("feat_all_pkt_rate",   "feat_all_frac_udp",         "pkt_x_udp"),
        ("feat_all_byte_cv",    "feat_all_byte_rate",        "burstiness"),
        ("feat_all_H_dst_port", "feat_all_frac_udp",         "port_ent_udp"),
        ("tw_std_byte_rate",    "feat_all_byte_rate",        "temporal_burst"),
        ("hhi_proxy_all",       "feat_all_byte_rate",        "hhi_x_rate"),
    ]
    for c1, c2, name in pairs:
        if c1 in df.columns and c2 in df.columns:
            col = f"ix_{name}"
            df[col] = df[c1] * df[c2]
            new_cols.append(col)

    # 5. Log1p of heavy-tailed rate features
    for s in SCALES:
        for fn in RATE_FEATS:
            src = f"feat_{s}_{fn}"
            if src in df.columns:
                col = f"log_{s}_{fn}"
                df[col] = np.log1p(np.abs(df[src]))
                new_cols.append(col)

    all_cols = base_feat_cols + new_cols
    print(f"[feat] +{len(new_cols)} engineered  total={len(all_cols)}")
    return df, all_cols


def load_data(feat_dir: Path, sample_frac: float = 1.0, mawi_dir: Path = None):
    files = sorted(feat_dir.glob("*.parquet"))
    if not files: print(f"[ERROR] No parquets in {feat_dir}"); sys.exit(1)
    print(f"[data] Loading {len(files)} CIC files ...")
    frames = [pd.read_parquet(f) for f in files]
    df_cic = pd.concat(frames, ignore_index=True)
    if sample_frac < 1.0:
        df_cic = df_cic.sample(frac=sample_frac, random_state=42)

    if mawi_dir is not None and mawi_dir.exists():
        mawi_files = sorted(mawi_dir.glob("features_*.parquet"))
        if mawi_files:
            print(f"[data] Loading {len(mawi_files)} MAWI files (all benign) ...")
            df_mawi = pd.concat([pd.read_parquet(f) for f in mawi_files], ignore_index=True)
            # MAWI must be all label=0
            df_mawi["label"] = 0
            # Sub-sample MAWI to avoid massive class imbalance (keep ~same size as CIC benign)
            n_cic_ben = int((df_cic["label"] == 0).sum())
            if len(df_mawi) > n_cic_ben * 2:
                df_mawi = df_mawi.sample(n=n_cic_ben * 2, random_state=42)
                print(f"[data] MAWI sub-sampled to {len(df_mawi):,} rows (2x CIC benign)")
            df = pd.concat([df_cic, df_mawi], ignore_index=True)
            print(f"[data] Combined: CIC={len(df_cic):,}  MAWI={len(df_mawi):,}  total={len(df):,}")
        else:
            print("[warn] --features-mawi dir has no parquets, ignoring")
            df = df_cic
    else:
        df = df_cic

    base_cols = [c for c in df.columns if c.startswith(FEAT_PREFIX)]
    df, feat_cols = build_advanced_features(df, base_cols)

    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e7, 1e7)
    print(f"[data] Final: {len(df):,} rows | {X.shape[1]} features | "
          f"benign={(y==0).sum():,}  attack={(y==1).sum():,}")
    return X, y, feat_cols


def split_and_scale(X, y):
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tv, y_tv, test_size=0.15/0.85, random_state=42, stratify=y_tv)
    # QuantileTransformer: correct for power-law distributed network features
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="uniform", random_state=42)
    X_tr = qt.fit_transform(X_tr)
    X_va = qt.transform(X_va)
    X_te = qt.transform(X_te)
    print(f"[split] train={len(X_tr):,}  val={len(X_va):,}  test={len(X_te):,}")
    return X_tr, X_va, X_te, y_tr, y_va, y_te, qt


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 9 — Focal Loss (correct product-rule derivation)
# Paper: Lin et al., RetinaNet 2017 (FAIR)
# ═══════════════════════════════════════════════════════════════════════════════
def focal_loss_obj(predt, dtrain, gamma=2.0, alpha=0.25):
    """
    Mathematically correct focal loss for XGBoost custom objective.
    Uses product rule:  d/dlogit [focal * ce] = d(focal)/dlogit * ce + focal * d(ce)/dlogit

    predt: raw scores (pre-sigmoid) from XGBoost
    Returns: (grad, hess) — XGBoost minimises sum(loss)
    """
    y   = dtrain.get_label()
    p   = np.clip(sigmoid(predt), 1e-7, 1 - 1e-7)

    # Class-balanced weights
    a_t = np.where(y == 1, alpha, 1 - alpha)       # alpha per class
    p_t = np.where(y == 1, p, 1 - p)               # prob of true class

    # Focal factor and its log
    focal = (1 - p_t) ** gamma
    log_pt = np.log(p_t)

    # d(focal)/d(logit):
    #   for y=1: d((1-p)^γ)/d(logit) = -γ*(1-p)^γ * p
    #   for y=0: d(p^γ)/d(logit)     =  γ*p^γ*(1-p)
    d_focal_dlogit = np.where(y == 1,
                               -gamma * focal * p,
                                gamma * focal * (1-p))

    # d(-log(p_t))/d(logit)  [= cross-entropy gradient w.r.t. logit]
    #   for y=1: -1/p * p*(1-p) = -(1-p) = p - 1 → (p - y) = (p-1)
    #   for y=0: 1/(1-p)*p*(1-p) = p → (p - y) = p
    ce_grad = p - y  # combined form: p - y_true

    # Full gradient via product rule
    grad = a_t * (d_focal_dlogit * (-log_pt) + focal * ce_grad)

    # Hessian: approximate via Fischer information
    # h ≈ a_t * focal * p_t * (1-p_t) * (γ*(1-p_t)/p_t + 1)
    hess = a_t * focal * p * (1-p)
    hess = np.clip(np.abs(hess), 1e-6, None)

    return grad, hess


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 7 — XGBoost with CMA-ES Optuna (sklearn API, log-loss → reliable)
# ═══════════════════════════════════════════════════════════════════════════════
def hpo_xgb_cmaes(X_tr, y_tr, X_va, y_va, spw, n_trials, timeout, hpo_sample):
    n_sub = max(int(len(X_tr) * hpo_sample), 8000)

    def objective(trial):
        idx = np.random.RandomState(trial.number).choice(len(X_tr), n_sub, replace=False)
        Xs, ys = X_tr[idx], y_tr[idx]
        params = dict(
            n_estimators         = trial.suggest_int("n_estimators", 200, 800),
            max_depth            = trial.suggest_int("max_depth", 4, 10),
            learning_rate        = trial.suggest_float("lr", 0.005, 0.15, log=True),
            subsample            = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree     = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            colsample_bylevel    = trial.suggest_float("colsample_bylevel", 0.4, 1.0),
            min_child_weight     = trial.suggest_int("min_child_weight", 1, 30),
            gamma                = trial.suggest_float("gamma", 0.0, 3.0),
            reg_alpha            = trial.suggest_float("reg_alpha", 1e-8, 5.0, log=True),
            reg_lambda           = trial.suggest_float("reg_lambda", 1e-8, 5.0, log=True),
            max_leaves           = trial.suggest_int("max_leaves", 31, 255),
            grow_policy          = "lossguide",
            scale_pos_weight     = spw,
            tree_method          = "hist",
            device               = XGB_DEVICE,
            eval_metric          = "aucpr",
            early_stopping_rounds= 25,
            random_state         = 42,
            n_jobs               = -1,
            verbosity            = 0,
        )
        m = xgb.XGBClassifier(**params)
        m.fit(Xs, ys, eval_set=[(X_va, y_va)], verbose=False)
        score = average_precision_score(y_va, m.predict_proba(X_va)[:,1])
        trial.report(score, 0)
        if trial.should_prune(): raise optuna.TrialPruned()
        return score

    # CMA-ES: models covariance between hyperparameters
    sampler = optuna.samplers.CmaEsSampler(
        seed=42, n_startup_trials=12, consider_pruned_trials=True)
    study = optuna.create_study(
        direction="maximize", sampler=sampler,
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=1, reduction_factor=3, bootstrap_count=0),
    )
    print(f"\n[XGB CMA-ES HPO] {n_trials} trials ...")
    study.optimize(objective, n_trials=n_trials, timeout=timeout,
                   show_progress_bar=True)
    print(f"[XGB] Best PR-AUC={study.best_value:.4f}  params={study.best_params}")
    return study


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 8 — LightGBM DART with constant-liar TPE
# ═══════════════════════════════════════════════════════════════════════════════
def hpo_lgb_dart(X_tr, y_tr, X_va, y_va, spw, n_trials, timeout, hpo_sample):
    n_sub = max(int(len(X_tr) * hpo_sample), 8000)

    def objective(trial):
        idx = np.random.RandomState(trial.number+999).choice(len(X_tr), n_sub, replace=False)
        Xs, ys = X_tr[idx], y_tr[idx]
        booster = trial.suggest_categorical("boosting_type", ["dart","gbdt"])
        params = dict(
            n_estimators      = trial.suggest_int("n_estimators", 200, 800),
            num_leaves        = trial.suggest_int("num_leaves", 31, 255),
            max_depth         = trial.suggest_int("max_depth", -1, 12),
            learning_rate     = trial.suggest_float("lr", 0.005, 0.15, log=True),
            subsample         = trial.suggest_float("subsample", 0.5, 1.0),
            subsample_freq    = trial.suggest_int("subsample_freq", 1, 5),
            colsample_bytree  = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            min_child_samples = trial.suggest_int("min_child_samples", 5, 100),
            reg_alpha         = trial.suggest_float("reg_alpha", 1e-8, 5.0, log=True),
            reg_lambda        = trial.suggest_float("reg_lambda", 1e-8, 5.0, log=True),
            drop_rate  = trial.suggest_float("drop_rate", 0.05, 0.3) if booster=="dart" else 0.0,
            skip_drop  = trial.suggest_float("skip_drop", 0.3, 0.7) if booster=="dart" else 0.5,
            max_drop   = trial.suggest_int("max_drop", 10, 50)       if booster=="dart" else 50,
            scale_pos_weight = spw,
            boosting_type    = booster,
            device_type      = LGB_DEVICE,
            random_state=42, n_jobs=-1, verbosity=-1,
        )
        cb = [lgb.early_stopping(25, verbose=False), lgb.log_evaluation(-1)]
        m = lgb.LGBMClassifier(**params)
        m.fit(Xs, ys, eval_set=[(X_va, y_va)], callbacks=cb)
        score = average_precision_score(y_va, m.predict_proba(X_va)[:,1])
        trial.report(score, 0)
        if trial.should_prune(): raise optuna.TrialPruned()
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=77, multivariate=True, n_startup_trials=12, constant_liar=True),
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=1, reduction_factor=3),
    )
    print(f"\n[LGB DART HPO] {n_trials} trials ...")
    study.optimize(objective, n_trials=n_trials, timeout=timeout,
                   show_progress_bar=True)
    print(f"[LGB] Best PR-AUC={study.best_value:.4f}  params={study.best_params}")
    return study


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 9 — Focal Loss XGBoost (LOW-LEVEL, on best XGB params)
# ═══════════════════════════════════════════════════════════════════════════════
def train_focal_xgb(xgb_best_params, X_full, y_full, X_va, y_va,
                    gamma=2.0, alpha=0.25, n_rounds=500):
    """
    Train XGBoost with focal loss using best HPO params as base.
    This isolates focal loss as an optional additive improvement.
    """
    print(f"\n[focal] Training XGBoost+FocalLoss (γ={gamma},α={alpha}) ...")
    base_p = {k: v for k, v in xgb_best_params.items()
              if k not in ("n_estimators","early_stopping_rounds","eval_metric",
                           "scale_pos_weight","random_state","n_jobs","verbosity",
                           "lr","device","tree_method","grow_policy")}
    lr_val = xgb_best_params.get("lr", xgb_best_params.get("learning_rate", 0.05))
    params = {**base_p,
              "learning_rate": lr_val,
              "tree_method": "hist",
              "device": XGB_DEVICE,
              "grow_policy": "lossguide",
              "verbosity": 0}

    dtrain = xgb.DMatrix(X_full, label=y_full)
    dval   = xgb.DMatrix(X_va,   label=y_va)

    obj = lambda p, d: focal_loss_obj(p, d, gamma=gamma, alpha=alpha)
    bst = xgb.train(params, dtrain, num_boost_round=n_rounds,
                    obj=obj, evals=[(dval,"val")],
                    verbose_eval=50)
    va_prob = sigmoid(bst.predict(dval))
    score   = average_precision_score(y_va, va_prob)
    print(f"[focal] Val PR-AUC = {score:.4f}")
    return bst, score


# ═══════════════════════════════════════════════════════════════════════════════
# Threshold optimisation + evaluation utils
# ═══════════════════════════════════════════════════════════════════════════════
def optimise_threshold(y_true, y_prob, metric="f1_macro"):
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, (y_prob >= t).astype(int),
                       average="macro" if metric=="f1_macro" else "binary",
                       zero_division=0) for t in thresholds]
    best_i = int(np.argmax(scores))
    best_t = float(thresholds[best_i])
    default_score = scores[np.argmin(np.abs(thresholds - 0.5))]
    print(f"[threshold] Best t={best_t:.3f}  {metric}={scores[best_i]:.4f}  "
          f"(default 0.5 → {default_score:.4f})")
    return best_t, thresholds, scores


def evaluate(name, y_true, y_prob, threshold, out_dir):
    y_pred = (y_prob >= threshold).astype(int)
    roc  = roc_auc_score(y_true, y_prob)
    pr   = average_precision_score(y_true, y_prob)
    f1   = f1_score(y_true, y_pred)
    f1m  = f1_score(y_true, y_pred, average="macro")
    acc  = (y_pred == y_true).mean()
    print(f"\n{'='*58}")
    print(f" {name}  (threshold={threshold:.3f})")
    print(f"{'='*58}")
    print(classification_report(y_true, y_pred, target_names=["Benign","Attack"]))
    print(f"  ROC-AUC={roc:.4f}  PR-AUC={pr:.4f}  F1-macro={f1m:.4f}  Acc={acc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign","Attack"],
                yticklabels=["Benign","Attack"],
                ax=ax, linewidths=0.5, linecolor=PANEL,
                cbar_kws={"shrink":0.8})
    ax.set_xlabel("Predicted",color=TEXT); ax.set_ylabel("Actual",color=TEXT)
    ax.set_title(f"{name}  F1={f1:.3f}  Acc={acc:.3f}",color=TEXT)
    ax.tick_params(colors="#A0A0A0")
    plt.tight_layout()
    plt.savefig(out_dir/f"cm_{name.lower().replace(' ','_')}.png",
                bbox_inches="tight", facecolor=BG)
    plt.close()
    return dict(roc_auc=roc, pr_auc=pr, f1_attack=f1, f1_macro=f1m,
                accuracy=acc, threshold=threshold)


def plot_curves(curve_data, out_dir):
    colours = [C_ATT, C_BEN, "#FFD54F", "#CE93D8"]
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    for ax in axes: ax.set_facecolor(PANEL)
    for (name,d), col in zip(curve_data.items(), colours):
        fpr,tpr,_ = roc_curve(d["y_true"],d["y_prob"])
        pre,rec,_ = precision_recall_curve(d["y_true"],d["y_prob"])
        roc = roc_auc_score(d["y_true"],d["y_prob"])
        pr  = average_precision_score(d["y_true"],d["y_prob"])
        axes[0].plot(fpr,tpr,color=col,lw=2,label=f"{name} {roc:.4f}")
        axes[1].plot(rec,pre,color=col,lw=2,label=f"{name} AP={pr:.4f}")
    axes[0].plot([0,1],[0,1],color="#555",ls="--",lw=1)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curves",color=TEXT)
    axes[0].legend(labelcolor=TEXT,facecolor=PANEL,edgecolor=GRID,fontsize=8)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curves",color=TEXT)
    axes[1].legend(labelcolor=TEXT,facecolor=PANEL,edgecolor=GRID,fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir/"roc_pr_v3.png",bbox_inches="tight",facecolor=BG)
    plt.close()


def plot_threshold_curve(thresholds, scores, best_t, out_dir):
    fig,ax = plt.subplots(figsize=(9,4)); ax.set_facecolor(PANEL)
    ax.plot(thresholds, scores, color=C_BEN, lw=2)
    ax.axvline(best_t,color=C_ATT,ls="--",lw=2,
               label=f"Best t={best_t:.3f}  F1-macro={max(scores):.4f}")
    ax.axvline(0.5,color="#888",ls=":",lw=1,label="Default t=0.5")
    ax.fill_between(thresholds, scores, alpha=0.15, color=C_BEN)
    ax.set_xlabel("Decision Threshold"); ax.set_ylabel("F1-macro")
    ax.set_title("Threshold Optimisation (Ensemble, Val Set)",color=TEXT)
    ax.legend(labelcolor=TEXT,facecolor=PANEL,edgecolor=GRID)
    ax.yaxis.grid(True,alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir/"threshold_v3.png",bbox_inches="tight",facecolor=BG)
    plt.close()


def plot_optuna_histories(studies, names, out_dir):
    fig, ax = plt.subplots(figsize=(11,4)); ax.set_facecolor(PANEL)
    colours = [C_ATT, C_BEN, "#FFD54F"]
    for (study, name), col in zip(zip(studies, names), colours):
        if study is None: continue
        tdf = study.trials_dataframe(attrs=("number","value","state"))
        tdf = tdf[tdf["state"]=="COMPLETE"].sort_values("number")
        if tdf.empty: continue
        ax.plot(tdf["number"], tdf["value"], color=col, alpha=0.5,
                marker="o", markersize=3, lw=1, label=f"{name} trials")
        ax.plot(tdf["number"], tdf["value"].cummax(), color=col,
                lw=2, label=f"{name} best")
    ax.set_xlabel("Trial #"); ax.set_ylabel("Val PR-AUC")
    ax.set_title("Optuna HPO Histories",color=TEXT)
    ax.legend(labelcolor=TEXT,facecolor=PANEL,edgecolor=GRID,fontsize=8)
    ax.yaxis.grid(True,alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir/"optuna_history_v3.png",bbox_inches="tight",facecolor=BG)
    plt.close()
    print("[plot] Optuna history saved")


def plot_feat_importance(importances, feat_cols, out_dir, top_n=25):
    idx  = np.argsort(importances)[::-1][:top_n]
    vals = importances[idx]
    nms  = [feat_cols[i].replace("feat_all_","[A]").replace("feat_10s_","[10s]")
                        .replace("feat_2s_","[2s]").replace("tw_std_","[Δ]")
                        .replace("tw_accel_","[∇]").replace("hhi_proxy_","[H]")
                        .replace("log_all_","[L]").replace("ix_","[×]")
            for i in idx]
    fig,ax = plt.subplots(figsize=(10,9)); ax.set_facecolor(PANEL)
    colors = [C_ATT if v > np.median(vals) else C_BEN for v in vals[::-1]]
    ax.barh(nms[::-1], vals[::-1], color=colors, edgecolor="none")
    ax.set_xlabel("Permutation Importance (val PR-AUC drop)",color=TEXT)
    ax.set_title(f"Top {top_n} Features  ([A]=all [Δ]=std [∇]=accel [H]=HHI [×]=interact)",
                 color=TEXT)
    ax.tick_params(colors="#A0A0A0",labelsize=8)
    ax.xaxis.grid(True,alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir/"feature_importance_v3.png",bbox_inches="tight",facecolor=BG)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features",   required=True)
    ap.add_argument("--out-dir",    default="models/stage_a_v3")
    ap.add_argument("--n-trials",   type=int,   default=40)
    ap.add_argument("--timeout",    type=int,   default=3600,
                    help="HPO timeout per model (seconds)")
    ap.add_argument("--hpo-sample", type=float, default=0.25)
    ap.add_argument("--features-mawi", default=None,
                    help="Optional MAWI benign feature dir to augment CIC training data")
    ap.add_argument("--sample-frac",type=float, default=1.0)
    ap.add_argument("--focal-gamma",type=float, default=2.0)
    ap.add_argument("--focal-alpha",type=float, default=0.25)
    ap.add_argument("--fast",       action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load + engineer features ────────────────────────────────────────────
    mawi_dir = Path(args.features_mawi) if args.features_mawi else None
    X, y, feat_cols = load_data(Path(args.features), args.sample_frac, mawi_dir=mawi_dir)
    X_tr,X_va,X_te,y_tr,y_va,y_te,qt = split_and_scale(X, y)

    n_ben = int((y_tr==0).sum()); n_att = int((y_tr==1).sum())
    spw   = round(n_ben / max(n_att,1), 4)
    print(f"[class] scale_pos_weight={spw:.3f}")

    with open(out_dir/"scaler_qt.pkl","wb") as f: pickle.dump(qt, f)
    with open(out_dir/"feat_cols.json","w") as f: json.dump(feat_cols, f)

    X_full = np.vstack([X_tr,X_va]); y_full = np.concatenate([y_tr,y_va])

    # ── Train models ────────────────────────────────────────────────────────
    if args.fast:
        print("\n[fast] Strong defaults — no HPO")
        # XGBoost (log-loss, reliable)
        xgb_defaults = dict(
            n_estimators=500, max_depth=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.75, colsample_bylevel=0.75,
            min_child_weight=5, gamma=0.3, reg_alpha=0.1, reg_lambda=1.0,
            max_leaves=127, grow_policy="lossguide",
            scale_pos_weight=spw, tree_method="hist", device=XGB_DEVICE,
            eval_metric="aucpr", early_stopping_rounds=25,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        mdl_xgb = xgb.XGBClassifier(**xgb_defaults)
        mdl_xgb.fit(X_full, y_full, eval_set=[(X_va,y_va)], verbose=False)

        # LightGBM DART
        lgb_defaults = dict(
            n_estimators=500, num_leaves=127, max_depth=8,
            learning_rate=0.05, subsample=0.8, subsample_freq=2,
            colsample_bytree=0.75, min_child_samples=20,
            reg_alpha=0.1, reg_lambda=1.0,
            drop_rate=0.1, skip_drop=0.5, max_drop=30,
            boosting_type="dart",
            scale_pos_weight=spw, device_type=LGB_DEVICE,
            random_state=42, n_jobs=-1, verbosity=-1,
        )
        mdl_lgb = lgb.LGBMClassifier(**lgb_defaults)
        mdl_lgb.fit(X_full, y_full)
        xgb_study = lgb_study = None
        xgb_best_params = xgb_defaults
    else:
        # XGBoost + CMA-ES
        xgb_study = hpo_xgb_cmaes(X_tr,y_tr,X_va,y_va,spw,
                                   args.n_trials, args.timeout, args.hpo_sample)
        xgb_best_params = xgb_study.best_params
        n_est_xgb = int(xgb_best_params.get("n_estimators",400)*1.1)
        lr_xgb    = xgb_best_params.get("lr", 0.05)
        xgb_fp = {k:v for k,v in xgb_best_params.items()
                  if k not in ("n_estimators","lr")}
        xgb_fp.update({"n_estimators": n_est_xgb,
                       "learning_rate": lr_xgb,
                       "scale_pos_weight": spw,
                       "tree_method": "hist", "device": XGB_DEVICE,
                       "grow_policy": "lossguide",
                       "random_state": 42, "n_jobs": -1, "verbosity": 0})
        mdl_xgb = xgb.XGBClassifier(**xgb_fp)
        mdl_xgb.fit(X_full, y_full, eval_set=[(X_va,y_va)], verbose=False)

        # LightGBM DART
        lgb_study = hpo_lgb_dart(X_tr,y_tr,X_va,y_va,spw,
                                  args.n_trials, args.timeout, args.hpo_sample)
        lgb_best = lgb_study.best_params
        n_est_lgb = int(lgb_best.get("n_estimators",400)*1.1)
        lr_lgb    = lgb_best.get("lr",0.05)
        lgb_fp = {k:v for k,v in lgb_best.items()
                  if k not in ("n_estimators","lr")}
        lgb_fp.update({"n_estimators": n_est_lgb,
                       "learning_rate": lr_lgb,
                       "scale_pos_weight": spw,
                       "device_type": LGB_DEVICE,
                       "random_state":42,"n_jobs":-1,"verbosity":-1})
        mdl_lgb = lgb.LGBMClassifier(**lgb_fp)
        mdl_lgb.fit(X_full, y_full)

        with open(out_dir/"xgb_study.pkl","wb") as f: pickle.dump(xgb_study,f)
        with open(out_dir/"lgb_study.pkl","wb") as f: pickle.dump(lgb_study,f)
        plot_optuna_histories([xgb_study,lgb_study],
                              ["XGB CMA-ES","LGB DART"], out_dir)

    print("\n[models] XGBoost + LightGBM trained on train+val")

    # ── Focal Loss XGBoost (on best XGB base params) ────────────────────────
    print("\n[focal] Testing focal loss as additive experiment ...")
    # Test on val only first to see if it beats log-loss XGBoost
    dtrain_small = max(8000, int(len(X_tr)*0.2))
    idx_fl = np.random.RandomState(0).choice(len(X_tr), dtrain_small, replace=False)
    dfl_tr = xgb.DMatrix(X_tr[idx_fl], label=y_tr[idx_fl])
    dfl_va = xgb.DMatrix(X_va, label=y_va)
    fl_params = dict(max_depth=7, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.75, max_leaves=127, grow_policy="lossguide",
                     reg_alpha=0.1, reg_lambda=1.0,
                     tree_method="hist", device=XGB_DEVICE, verbosity=0)
    fl_obj  = lambda p,d: focal_loss_obj(p, d, gamma=args.focal_gamma, alpha=args.focal_alpha)
    bst_fl  = xgb.train(fl_params, dfl_tr, num_boost_round=300,
                        obj=fl_obj, evals=[(dfl_va,"val")], verbose_eval=50)
    fl_va_prob = sigmoid(bst_fl.predict(dfl_va))
    fl_pr_auc  = average_precision_score(y_va, fl_va_prob)
    print(f"[focal] Val PR-AUC = {fl_pr_auc:.4f}  "
          f"(XGB log-loss val = {average_precision_score(y_va, mdl_xgb.predict_proba(X_va)[:,1]):.4f})")

    # ── Val probabilities for blending + threshold ─────────────────────────
    va_xgb = mdl_xgb.predict_proba(X_va)[:,1]
    va_lgb = mdl_lgb.predict_proba(X_va)[:,1]

    # Permutation importance — sample val to avoid OOM on large datasets
    print("\n[feat_sel] Permutation importance (sampled val, n_jobs=1) ...")
    PI_SAMPLE = 10_000
    pi_idx = np.random.RandomState(42).choice(len(X_va), min(PI_SAMPLE, len(X_va)), replace=False)
    X_va_pi = X_va[pi_idx]; y_va_pi = y_va[pi_idx]
    fi = permutation_importance(mdl_lgb, X_va_pi, y_va_pi, n_repeats=5,
                                random_state=42, scoring="average_precision",
                                n_jobs=1)   # n_jobs=1 avoids multi-process array copies
    plot_feat_importance(fi.importances_mean, feat_cols, out_dir)

    # 3-way blend: XGB + LGB + (focal if better)
    use_focal = fl_pr_auc > average_precision_score(y_va, va_xgb)
    print(f"[focal] Including focal XGB in ensemble: {use_focal}")

    best_score = 0.0
    best_weights = (0.5, 0.5, 0.0)
    cands = np.linspace(0, 1, 11)
    for w1 in cands:
        for w2 in cands:
            w3 = 1 - w1 - w2
            if w3 < 0: continue
            blend =  w1*va_xgb + w2*va_lgb + (w3*fl_va_prob if use_focal else 0)
            if not use_focal:
                if w1+w2 < 0.01: continue
                blend = (w1*va_xgb + w2*va_lgb) / (w1+w2+1e-9)
            s = average_precision_score(y_va, blend)
            if s > best_score:
                best_score, best_weights = s, (w1, w2, w3)

    w1, w2, w3 = best_weights
    if not use_focal: w3 = 0.0
    total = w1 + w2 + w3 + 1e-9
    w1,w2,w3 = w1/total, w2/total, w3/total
    va_ens = w1*va_xgb + w2*va_lgb + w3*fl_va_prob
    print(f"[ensemble] w_xgb={w1:.2f}  w_lgb={w2:.2f}  w_focal={w3:.2f}  "
          f"val PR-AUC={best_score:.4f}")

    # Threshold optimisation on ensemble val probs
    best_t, thresholds, scores = optimise_threshold(y_va, va_ens, "f1_macro")
    plot_threshold_curve(thresholds, scores, best_t, out_dir)

    # ── Test evaluation ────────────────────────────────────────────────────
    te_xgb = mdl_xgb.predict_proba(X_te)[:,1]
    te_lgb = mdl_lgb.predict_proba(X_te)[:,1]
    te_fl  = sigmoid(bst_fl.predict(xgb.DMatrix(X_te)))
    te_ens = w1*te_xgb + w2*te_lgb + w3*te_fl

    r_xgb = evaluate("XGBoost CMA-ES",  y_te, te_xgb, 0.5,    out_dir)
    r_lgb = evaluate("LightGBM DART",   y_te, te_lgb, 0.5,    out_dir)
    r_ens = evaluate("Ensemble",         y_te, te_ens, 0.5,    out_dir)
    r_opt = evaluate("Ensemble+ThreshOPT",y_te, te_ens, best_t, out_dir)

    plot_curves({
        "XGB CMA-ES":     {"y_true":y_te,"y_prob":te_xgb},
        "LGB DART":       {"y_true":y_te,"y_prob":te_lgb},
        "Ensemble+OPT":   {"y_true":y_te,"y_prob":te_ens},
    }, out_dir)

    # ── Save ────────────────────────────────────────────────────────────────
    with open(out_dir/"xgb_cmaes.pkl","wb") as f:   pickle.dump(mdl_xgb, f)
    with open(out_dir/"lgb_dart.pkl","wb") as f:    pickle.dump(mdl_lgb, f)
    bst_fl.save_model(str(out_dir/"xgb_focal.ubj"))

    meta = dict(
        blend_weights=dict(xgb=float(w1), lgb=float(w2), focal=float(w3)),
        best_threshold=float(best_t),
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        focal_used=use_focal,
        n_features=len(feat_cols),
        results=dict(xgb=r_xgb, lgb=r_lgb, ensemble=r_ens, optimised=r_opt),
    )
    with open(out_dir/"meta.json","w") as f: json.dump(meta, f, indent=2)

    print(f"\n{'='*58}")
    print(f" SUMMARY")
    print(f"{'='*58}")
    print(f"  XGB CMA-ES  : F1-macro={r_xgb['f1_macro']:.4f}  Acc={r_xgb['accuracy']:.4f}")
    print(f"  LGB DART    : F1-macro={r_lgb['f1_macro']:.4f}  Acc={r_lgb['accuracy']:.4f}")
    print(f"  Ensemble    : F1-macro={r_ens['f1_macro']:.4f}  Acc={r_ens['accuracy']:.4f}")
    print(f"  +ThreshOPT  : F1-macro={r_opt['f1_macro']:.4f}  Acc={r_opt['accuracy']:.4f}")
    print(f"\n[done] {out_dir.resolve()}")


if __name__ == "__main__":
    main()
