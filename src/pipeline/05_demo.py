#!/usr/bin/env python3
"""
05_demo.py — Professor-ready DDoS detection demonstration.

Uses REAL held-out CIC test data (not synthetic flows) for honest results.
Generates publication-quality plots for each attack type.

Usage:
  python src/pipeline/05_demo.py --model models/v2 --windows data/windows
"""

import argparse, json, sys, warnings
import numpy as np, pandas as pd
import xgboost as xgb
import lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.metrics import (
    precision_recall_curve, roc_curve, roc_auc_score,
    average_precision_score, confusion_matrix
)
from sklearn.model_selection import train_test_split
from collections import Counter
warnings.filterwarnings("ignore")


def load_data_and_model(windows_dir, model_dir):
    with open(windows_dir / "meta.json") as f:
        meta = json.load(f)
    feat_cols = meta["feature_cols"]

    with open(model_dir / "feature_cols.json") as f:
        feat_cols_model = json.load(f)
    with open(model_dir / "meta.json") as f:
        mmeta = json.load(f)

    bst_xgb = xgb.Booster(); bst_xgb.load_model(model_dir / "xgb.json")
    bst_lgb = lgb.Booster(model_file=str(model_dir / "lgb.txt"))
    wx, wl  = mmeta["blend_weights"]["xgb"], mmeta["blend_weights"]["lgb"]
    thr     = mmeta["best_threshold"]

    shards = sorted(windows_dir.glob("windows-*.parquet"))
    df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    print(f"[data] {len(df):,} rows, {len(shards)} shards")

    X  = df[feat_cols_model].values.astype(np.float32)
    y  = (df["label"] > 0).astype(int).values
    tags = df["tag"].values
    strat = tags.copy()
    cnt = Counter(strat)
    strat = np.array([t if cnt[t] >= 50 else ("attack_rare" if t != "benign" else "benign")
                      for t in strat])

    mask = X.sum(axis=1) != 0
    X, y, tags, strat = X[mask], y[mask], tags[mask], strat[mask]
    X = np.nan_to_num(X, 0.0)

    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.15, random_state=42, stratify=strat)
    X_te, y_te, tags_te = X[idx_te], y[idx_te], tags[idx_te]

    dm = xgb.DMatrix(X_te, feature_names=feat_cols_model)
    p_xgb = bst_xgb.predict(dm)
    p_lgb = bst_lgb.predict(X_te)
    scores = wx * p_xgb + wl * p_lgb

    return scores, y_te, tags_te, thr, feat_cols_model, bst_xgb


def plot_per_attack(scores, y_te, tags_te, thr, out_dir):
    ATTACK_TAGS = ["SYN","UDP","DNS","NTP","MSSQL","TFTP","LDAP",
                   "NetBIOS","SNMP","SSDP","PortMap","UDP-Lag","WebDDoS"]
    results, det_rates = [], []

    for tag in ATTACK_TAGS:
        mask = (tags_te == tag) & (y_te == 1)
        n    = mask.sum()
        if n == 0: continue
        det  = (scores[mask] >= thr).sum()
        rate = det / n * 100
        results.append({"tag": tag, "n": n, "det": det, "rate": rate})
        det_rates.append(rate)

    # False positive rate on benign
    ben_mask = (tags_te == "benign")
    fp_rate  = (scores[ben_mask] >= thr).mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#0d1117")

    # Left: per-attack detection bars
    ax = axes[0]
    ax.set_facecolor("#161b22")
    tags_l = [r["tag"] for r in results]
    rates  = [r["rate"] for r in results]
    colors = ["#2ea043" if r >= 80 else "#d29922" if r >= 60 else "#f85149" for r in rates]
    bars = ax.barh(tags_l, rates, color=colors, edgecolor="#30363d", height=0.6)
    ax.axvline(70, color="#58a6ff", ls="--", lw=1.5, alpha=0.7, label="70% target")
    ax.axvline(80, color="#3fb950", ls="--", lw=1.5, alpha=0.7, label="80% target")
    for bar, r in zip(bars, rates):
        ax.text(min(r + 1, 97), bar.get_y() + bar.get_height()/2,
                f"{r:.0f}%", va="center", fontsize=10,
                color="#e6edf3", fontweight="bold")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Detection Rate (%)", color="#8b949e", fontsize=12)
    ax.set_title("Per-Attack Detection Rate\n(Real CIC-DDoS2019 Test Data)",
                 color="#e6edf3", fontsize=13, fontweight="bold")
    ax.tick_params(colors="#8b949e")
    ax.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#8b949e", fontsize=9)
    for spine in ax.spines.values(): spine.set_edgecolor("#30363d")
    ax.text(0.02, -0.12,
            f"Benign FPR: {fp_rate:.1f}%  |  Threshold: {thr:.3f}  |  n={ben_mask.sum():,} benign windows",
            transform=ax.transAxes, color="#8b949e", fontsize=9)

    # Right: PR curve overall
    ax2 = axes[1]
    ax2.set_facecolor("#161b22")
    prec, rec, th = precision_recall_curve(y_te, scores)
    prauc = average_precision_score(y_te, scores)
    ax2.plot(rec, prec, color="#58a6ff", lw=2.5, label=f"Ensemble (PR-AUC = {prauc:.3f})")
    # Mark operating point
    idx_op = np.argmin(np.abs(th - thr)) if len(th) else 0
    ax2.scatter(rec[idx_op], prec[idx_op], color="#f0883e", s=120, zorder=5,
                label=f"Operating point (thr={thr:.2f})", edgecolors="#e6edf3", linewidth=1)
    ax2.fill_between(rec, prec, alpha=0.1, color="#58a6ff")
    ax2.set_xlabel("Recall", color="#8b949e", fontsize=12)
    ax2.set_ylabel("Precision", color="#8b949e", fontsize=12)
    ax2.set_title("Precision-Recall Curve\n(XGB 0.7 + LGB 0.3 Ensemble)",
                  color="#e6edf3", fontsize=13, fontweight="bold")
    ax2.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#8b949e", fontsize=10)
    ax2.tick_params(colors="#8b949e")
    ax2.grid(True, alpha=0.15, color="#30363d")
    for spine in ax2.spines.values(): spine.set_edgecolor("#30363d")

    plt.tight_layout(pad=2.0)
    out = out_dir / "demo_detection.png"
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"[plot] {out}")
    return results, fp_rate


def plot_score_distributions(scores, y_te, thr, out_dir):
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ben_scores = scores[y_te == 0]
    atk_scores = scores[y_te == 1]

    bins = np.linspace(0, 1, 80)
    ax.hist(ben_scores, bins=bins, color="#1f6feb", alpha=0.7, label=f"Benign ({len(ben_scores):,})", density=True)
    ax.hist(atk_scores, bins=bins, color="#f85149", alpha=0.7, label=f"Attack ({len(atk_scores):,})", density=True)
    ax.axvline(thr, color="#f0883e", lw=2.5, ls="--", label=f"Decision threshold ({thr:.3f})")
    ax.set_xlabel("Attack Probability Score", color="#8b949e", fontsize=12)
    ax.set_ylabel("Density", color="#8b949e", fontsize=12)
    ax.set_title("Score Distributions: Benign vs Attack",
                 color="#e6edf3", fontsize=14, fontweight="bold")
    ax.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=11)
    ax.tick_params(colors="#8b949e")
    ax.grid(True, alpha=0.15, color="#30363d")
    for spine in ax.spines.values(): spine.set_edgecolor("#30363d")

    # Annotations
    ax.text(thr/2, ax.get_ylim()[1]*0.85, "BENIGN ZONE",
            ha="center", color="#1f6feb", fontsize=12, fontweight="bold", alpha=0.8)
    ax.text((thr + 1)/2, ax.get_ylim()[1]*0.85, "ATTACK ZONE",
            ha="center", color="#f85149", fontsize=12, fontweight="bold", alpha=0.8)

    out = out_dir / "demo_score_dist.png"
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"[plot] {out}")


def plot_feature_importance(bst_xgb, feat_cols, out_dir):
    # Get importance with feature names mapped
    raw = bst_xgb.get_score(importance_type="gain")
    if not raw:
        return
    # Map f0/f1 names to actual feature names
    named = {}
    for k, v in raw.items():
        if k.startswith("f") and k[1:].isdigit():
            idx = int(k[1:])
            name = feat_cols[idx] if idx < len(feat_cols) else k
        else:
            name = k
        named[name] = v
    top   = sorted(named.items(), key=lambda x: x[1], reverse=True)[:20]
    names = [t[0] for t in top]
    vals  = [t[1] for t in top]

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    color_map = {"syn": "#f85149", "udp": "#d29922", "zero_resp": "#f85149",
                 "tcp": "#58a6ff", "flow": "#3fb950", "byte": "#3fb950",
                 "dns": "#d2a8ff", "ntp": "#d2a8ff", "purity": "#58a6ff",
                 "amp": "#d29922", "accel": "#f0883e"}
    def get_color(name):
        n = name.lower()
        for kw, c in color_map.items():
            if kw in n:
                return c
        return "#8b949e"

    colors = [get_color(n) for n in names]
    bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1],
                   edgecolor="#30363d", height=0.7)
    ax.set_xlabel("Feature Importance (Gain)", color="#8b949e", fontsize=12)
    ax.set_title("Top 20 Most Important Features\n(XGBoost — Information Gain)",
                 color="#e6edf3", fontsize=13, fontweight="bold")
    ax.tick_params(colors="#8b949e", labelsize=9)
    ax.grid(True, axis="x", alpha=0.15, color="#30363d")
    for spine in ax.spines.values(): spine.set_edgecolor("#30363d")

    legend_patches = [
        mpatches.Patch(color="#f85149", label="SYN/Zero-response features"),
        mpatches.Patch(color="#3fb950", label="Rate features"),
        mpatches.Patch(color="#58a6ff", label="Protocol features"),
        mpatches.Patch(color="#f0883e", label="Acceleration features"),
        mpatches.Patch(color="#d2a8ff", label="Amplification features"),
    ]
    ax.legend(handles=legend_patches, facecolor="#21262d", edgecolor="#30363d",
              labelcolor="#e6edf3", fontsize=9, loc="lower right")

    out = out_dir / "demo_feature_importance.png"
    plt.tight_layout()
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"[plot] {out}")


def print_summary(results, fp_rate, scores, y_te, thr):
    roc  = roc_auc_score(y_te, scores)
    pr   = average_precision_score(y_te, scores)
    preds = (scores >= thr).astype(int)
    rec  = (preds[y_te == 1]).mean()
    prec_v = (y_te[preds == 1]).mean() if preds.sum() > 0 else 0

    print("\n" + "="*65)
    print("  DEMO RESULTS — CIC-DDoS2019 + MAWI Backbone Test Set")
    print("="*65)
    print(f"  ROC-AUC:   {roc:.4f}")
    print(f"  PR-AUC:    {pr:.4f}")
    print(f"  Precision: {prec_v:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  FPR:       {fp_rate:.2f}%")
    print(f"  Threshold: {thr:.3f}")
    print()
    print(f"  {'Attack Type':15s}  {'N Test':>8}  {'Detected':>10}  {'Rate':>7}  Pass?")
    print("  " + "-"*55)
    n_pass = 0
    for r in results:
        target = 80.0 if r["tag"] in ("SYN", "UDP") else 70.0
        passed = r["rate"] >= target
        n_pass += int(passed)
        mark = "PASS" if passed else "FAIL"
        print(f"  {r['tag']:15s}  {r['n']:>8,}  {r['det']:>6,}/{r['n']:<6,}  "
              f"{r['rate']:>5.1f}%  {mark}")
    print(f"\n  {n_pass}/{len(results)} attack types pass target thresholds")
    print(f"  Benign FPR = {fp_rate:.1f}% (target: <5%)")
    print("="*65)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",   default="models/v2")
    ap.add_argument("--windows", default="data/windows")
    ap.add_argument("--out",     default="results/demo")
    ap.add_argument("--exclude-features", nargs="+", default=None, metavar="KW",
                    help="Ignored — model already knows its features from feature_cols.json")
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    scores, y_te, tags_te, thr, feat_cols, bst_xgb = load_data_and_model(
        Path(args.windows), Path(args.model))

    results, fp_rate = plot_per_attack(scores, y_te, tags_te, thr, out_dir)
    plot_score_distributions(scores, y_te, thr, out_dir)
    plot_feature_importance(bst_xgb, feat_cols, out_dir)
    print_summary(results, fp_rate, scores, y_te, thr)

    report = {
        "roc_auc": round(roc_auc_score(y_te, scores), 4),
        "pr_auc":  round(average_precision_score(y_te, scores), 4),
        "fpr":     round(fp_rate, 2),
        "threshold": thr,
        "per_attack": [{"tag": r["tag"], "n": int(r["n"]),
                        "det": int(r["det"]), "rate": round(r["rate"], 1)} for r in results],
    }
    with open(out_dir / "demo_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[done] Report + plots saved to {out_dir}")


if __name__ == "__main__":
    main()
