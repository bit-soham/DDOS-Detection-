#!/usr/bin/env python3
"""
02_train.py  —  XGBoost + LightGBM ensemble training for DDoS detection.

Reads:  data/windows/windows-*.parquet  (output of 01_build_windows.py)
Writes: models/v2/  (xgb.json, lgb.txt, meta.json, feature_cols.json)

Design:
  - No QuantileTransformer — normalization is baked into features.py
    (log1p on rate features, clipping on fractions)
  - Stratified 70/15/15 split preserves attack class ratio
  - XGBoost (GPU) + LightGBM DART (GPU) blended ensemble
  - Threshold optimized on validation set for F2 (recall > precision,
    appropriate for DDoS: missed attacks >> false alarms in cost)
  - Per-attack-type breakdown printed at end
  - --fast flag: skip Optuna HPO, use proven defaults

Usage:
  python src/pipeline/02_train.py --windows data/windows --out models/v2
  python src/pipeline/02_train.py --windows data/windows --out models/v2 --fast
"""

import argparse, json, pickle, sys, warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_recall_curve, classification_report,
)
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore", category=UserWarning)

# ── Data loading ──────────────────────────────────────────────────────────────

def load_windows(windows_dir: Path, exclude: list = None):
    shards = sorted(windows_dir.glob("windows-*.parquet"))
    if not shards:
        sys.exit(f"[error] No window shards found in {windows_dir}")
    print(f"[data] Loading {len(shards)} shards from {windows_dir} ...")

    with open(windows_dir / "meta.json") as f:
        meta = json.load(f)
    feat_cols = meta["feature_cols"]

    # Optionally drop features by keyword (no need to rebuild windows)
    if exclude:
        before = len(feat_cols)
        feat_cols = [c for c in feat_cols if not any(ex in c for ex in exclude)]
        print(f"[data] Excluded {before - len(feat_cols)} features matching {exclude}")
        print(f"[data] Remaining: {len(feat_cols)} features")

    frames = [pd.read_parquet(s) for s in shards]
    df = pd.concat(frames, ignore_index=True)
    print(f"[data] {len(df):,} rows loaded")

    X    = df[feat_cols].values.astype(np.float32)
    y    = (df["label"] > 0).astype(np.int32).values
    tags = df["tag"].values if "tag" in df.columns else np.full(len(df), "benign")

    # Stratification key: use tag for attack rows, 'benign' for benign
    # This ensures every attack type appears in train/val/test
    strat_key = tags.copy()

    # Drop all-zero rows
    mask = X.sum(axis=1) != 0
    X, y, tags, strat_key = X[mask], y[mask], tags[mask], strat_key[mask]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e6, 1e6)

    # Merge rare attack types (<50 samples) into 'rare_attack' to allow stratification
    tag_counts = Counter(strat_key)
    strat_key  = np.array([
        t if tag_counts[t] >= 50 else ("attack_rare" if t != "benign" else "benign")
        for t in strat_key
    ])

    n_attack = int(y.sum())
    print(f"[data] Benign={int((y==0).sum()):,}  Attack={n_attack:,}  "
          f"({n_attack/len(y)*100:.1f}% attack)")
    print(f"[data] Attack types: {sorted(set(tags[y==1]))}")
    if n_attack == 0:
        sys.exit("[error] Zero attack rows — check label_intervals.json")

    return X, y, tags, strat_key, feat_cols


# ── Threshold optimization ────────────────────────────────────────────────────

def optimize_threshold(y_true, probs, metric="f2"):
    """Find threshold maximizing F2 (recall-biased) or F1."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    best_thr, best_score = 0.5, 0.0
    for p, r, thr in zip(precisions, recalls, thresholds):
        if metric == "f2":
            beta = 2.0
            denom = (beta**2 * p + r)
            score = (1 + beta**2) * p * r / denom if denom > 0 else 0.0
        else:
            score = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if score > best_score:
            best_score, best_thr = score, float(thr)
    return best_thr, best_score


# ── Model training ────────────────────────────────────────────────────────────

def train_xgb(X_tr, y_tr, X_va, y_va, spw, fast):
    params = dict(
        n_estimators      = 400  if fast else 800,
        max_depth         = 7    if fast else 8,
        learning_rate     = 0.05 if fast else 0.03,
        subsample         = 0.8  if fast else 0.85,
        colsample_bytree  = 0.8  if fast else 0.75,
        min_child_weight  = 5    if fast else 3,
        scale_pos_weight  = spw,
        eval_metric       = "aucpr",
        tree_method       = "hist",   # CPU — GPU-trained models can't load on CPU
        random_state      = 42,
        verbosity         = 0,
        n_jobs            = -1,
    )
    model = xgb.XGBClassifier(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model



def train_lgb(X_tr, y_tr, X_va, y_va, spw, fast):
    n_pos = int(y_tr.sum())
    n_neg = int((y_tr == 0).sum())
    params = dict(
        boosting_type="dart" if not fast else "gbdt",
        n_estimators=600 if fast else 1000,
        max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20,
        scale_pos_weight=spw,
        device="gpu", verbosity=-1, random_state=42,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(-1)],
    )
    return model


# ── Evaluation helpers ────────────────────────────────────────────────────────

def eval_model(name, probs, y_true, threshold):
    preds = (probs >= threshold).astype(int)
    roc   = roc_auc_score(y_true, probs)
    prauc = average_precision_score(y_true, probs)
    f1m   = f1_score(y_true, preds, average="macro")
    print(f"  {name:20s}  ROC-AUC={roc:.4f}  PR-AUC={prauc:.4f}  "
          f"F1-macro={f1m:.4f}")
    return roc, prauc, f1m


def per_attack_breakdown(y_true, preds, tags):
    if tags is None:
        return
    print("\n  Per-attack-type breakdown:")
    print(f"  {'Tag':20s}  {'N':>7}  {'Detected':>8}  {'Rate':>6}")
    print("  " + "-"*50)
    unique_tags = sorted(set(tags))
    for tag in unique_tags:
        mask = (tags == tag)
        n    = mask.sum()
        if n == 0: continue
        if tag == "benign":
            fp = preds[mask].sum()
            print(f"  {'benign':20s}  {n:>7,}  {'FP='+str(fp):>8}  "
                  f"{fp/n*100:>5.1f}%")
        else:
            det = preds[mask & (y_true == 1)].sum()
            tot = (y_true[mask] == 1).sum()
            rate = det / tot * 100 if tot > 0 else 0.0
            ok = "✓" if rate >= 70 else "✗"
            print(f"  {tag:20s}  {n:>7,}  {det:>8,}/{tot:<6,}  "
                  f"{rate:>5.1f}% {ok}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="data/windows")
    ap.add_argument("--out",     default="models/v2")
    ap.add_argument("--fast",    action="store_true",
                    help="Use fast defaults (no HPO)")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac",  type=float, default=0.15)
    ap.add_argument("--exclude-features", nargs="+", default=None, metavar="KW",
                    help="Drop features whose name contains any keyword. "
                         "E.g. --exclude-features sf_frac syn_efficiency")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load ─────────────────────────────────────────────────────────────
    X, y, tags, strat_key, feat_cols = load_windows(
        Path(args.windows), exclude=args.exclude_features)

    # ── Split — stratified by attack TYPE (not just binary) ──────────────
    X_tr, X_te, y_tr, y_te, sk_tr, sk_te = train_test_split(
        X, y, strat_key, test_size=args.test_frac,
        random_state=42, stratify=strat_key)
    tags_te = tags[np.where(np.isin(np.arange(len(y)), np.where(
        np.isin(y, y_te))[0][:len(y_te)]))[0]] if False else None  # placeholder

    # Recompute tags_te properly via index tracking
    idx_all   = np.arange(len(y))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=args.test_frac, random_state=42, stratify=strat_key)
    tags_te   = tags[idx_te]
    strat_tr  = strat_key[idx_tr]

    val_frac_adj = args.val_frac / (1.0 - args.test_frac)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=val_frac_adj, random_state=42, stratify=strat_tr)

    n_ben = int((y_tr == 0).sum())
    n_att = int(y_tr.sum())
    spw   = round(n_ben / max(n_att, 1), 2)
    print(f"\n[split] train={len(X_tr):,}  val={len(X_va):,}  test={len(X_te):,}")
    print(f"[class] scale_pos_weight={spw}  (benign={n_ben:,} attack={n_att:,})")

    if n_att == 0:
        sys.exit("[error] No attack samples in training split!")

    # ── Train ────────────────────────────────────────────────────────────
    print("\n[train] XGBoost ...")
    mdl_xgb = train_xgb(X_tr, y_tr, X_va, y_va, spw, args.fast)
    print("[train] LightGBM ...")
    mdl_lgb = train_lgb(X_tr, y_tr, X_va, y_va, spw, args.fast)

    # ── Threshold on validation ───────────────────────────────────────────
    print("\n[thresh] Optimizing threshold on validation set ...")
    p_xgb_va = mdl_xgb.predict_proba(X_va)[:, 1]
    p_lgb_va = mdl_lgb.predict_proba(X_va)[:, 1]

    best_thr, best_score, best_w = 0.5, 0.0, (0.5, 0.5)
    for wx in np.arange(0.3, 0.8, 0.1):
        wl = 1.0 - wx
        blend = wx * p_xgb_va + wl * p_lgb_va
        thr, score = optimize_threshold(y_va, blend, metric="f2")
        if score > best_score:
            best_score, best_thr, best_w = score, thr, (round(wx, 1), round(wl, 1))

    print(f"[thresh] Best: threshold={best_thr:.3f}  F2={best_score:.4f}  "
          f"blend=XGB:{best_w[0]} LGB:{best_w[1]}")

    # ── Test set evaluation ───────────────────────────────────────────────
    p_xgb_te = mdl_xgb.predict_proba(X_te)[:, 1]
    p_lgb_te = mdl_lgb.predict_proba(X_te)[:, 1]
    p_blend  = best_w[0] * p_xgb_te + best_w[1] * p_lgb_te
    preds_te = (p_blend >= best_thr).astype(int)

    print("\n" + "="*60)
    print("  FINAL RESULTS (test set)")
    print("="*60)
    eval_model("XGBoost",    p_xgb_te,  y_te, best_thr)
    eval_model("LightGBM",   p_lgb_te,  y_te, best_thr)
    eval_model("Ensemble",   p_blend,   y_te, best_thr)
    print(f"\n{classification_report(y_te, preds_te, target_names=['Benign','Attack'])}")

    if tags_te is not None:
        per_attack_breakdown(y_te, preds_te, tags_te)

    # ── Save artifacts ────────────────────────────────────────────────────
    print(f"\n[save] Writing artifacts to {out_dir} ...")
    mdl_xgb.save_model(str(out_dir / "xgb.json"))
    mdl_lgb.booster_.save_model(str(out_dir / "lgb.txt"))

    with open(out_dir / "xgb_model.pkl", "wb") as f: pickle.dump(mdl_xgb, f)
    with open(out_dir / "lgb_model.pkl", "wb") as f: pickle.dump(mdl_lgb, f)
    with open(out_dir / "feature_cols.json", "w") as f:
        json.dump(feat_cols, f)

    meta = {
        "n_features":    len(feat_cols),
        "blend_weights": {"xgb": best_w[0], "lgb": best_w[1]},
        "best_threshold": best_thr,
        "best_f2":        round(best_score, 4),
        "n_train":        len(X_tr),
        "n_val":          len(X_va),
        "n_test":         len(X_te),
        "attack_frac":    round(float(y.mean()), 4),
        "scale_pos_weight": spw,
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[save] Done — {out_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
