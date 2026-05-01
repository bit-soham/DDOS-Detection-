#!/usr/bin/env python3
"""
03_evaluate.py  —  Detailed evaluation of trained Stage-A DDoS detector.

Reads:  --model  models/v2/
        --windows data/windows/   (or --test-only: just the held-out subset)

Outputs:
  results/eval/pr_curve.png
  results/eval/roc_curve.png
  results/eval/confusion.png
  results/eval/score_distributions.png
  results/eval/report.json

Usage:
  python src/pipeline/03_evaluate.py --model models/v2 --windows data/windows
"""

import argparse, json, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_recall_curve, roc_curve, confusion_matrix,
    ConfusionMatrixDisplay, classification_report,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def load_model(model_dir: Path):
    import pickle
    with open(model_dir / "xgb_model.pkl", "rb") as f: mdl_xgb = pickle.load(f)
    with open(model_dir / "lgb_model.pkl", "rb") as f: mdl_lgb = pickle.load(f)
    with open(model_dir / "meta.json") as f:            meta = json.load(f)
    with open(model_dir / "feature_cols.json") as f:    feat_cols = json.load(f)
    return mdl_xgb, mdl_lgb, meta, feat_cols


def load_test_data(windows_dir: Path, feat_cols: list, test_frac: float):
    shards = sorted(windows_dir.glob("windows-*.parquet"))
    frames = [pd.read_parquet(s) for s in shards]
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=feat_cols[:3])

    # Use last test_frac chronologically as test set
    df = df.sort_values("t").reset_index(drop=True)
    n_test = int(len(df) * test_frac)
    df_te  = df.iloc[-n_test:]

    X_te   = df_te[feat_cols].values.astype(np.float32)
    X_te   = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
    y_te   = (df_te["label"] > 0).astype(int).values
    tags   = df_te["tag"].values if "tag" in df_te.columns else None
    return X_te, y_te, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",   default="models/v2")
    ap.add_argument("--windows", default="data/windows")
    ap.add_argument("--out",     default="results/eval")
    ap.add_argument("--test-frac", type=float, default=0.15)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mdl_xgb, mdl_lgb, meta, feat_cols = load_model(Path(args.model))
    bw  = meta["blend_weights"]
    thr = meta["best_threshold"]
    wx, wl = bw["xgb"], bw["lgb"]

    print(f"[eval] Loading test windows from {args.windows} ...")
    X_te, y_te, tags = load_test_data(
        Path(args.windows), feat_cols, args.test_frac)
    print(f"[eval] Test set: {len(X_te):,} rows, "
          f"attack={int(y_te.sum()):,} ({y_te.mean()*100:.1f}%)")

    p_xgb   = mdl_xgb.predict_proba(X_te)[:, 1]
    p_lgb   = mdl_lgb.predict_proba(X_te)[:, 1]
    p_blend = wx * p_xgb + wl * p_lgb
    preds   = (p_blend >= thr).astype(int)

    roc   = roc_auc_score(y_te, p_blend)
    prauc = average_precision_score(y_te, p_blend)
    f1m   = f1_score(y_te, preds, average="macro")
    print(f"\n[eval] ROC-AUC={roc:.4f}  PR-AUC={prauc:.4f}  "
          f"F1-macro={f1m:.4f}  threshold={thr:.3f}")
    print(f"\n{classification_report(y_te, preds, target_names=['Benign','Attack'])}")

    # ── PR curve ─────────────────────────────────────────────────────────
    prec, rec, th = precision_recall_curve(y_te, p_blend)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rec, prec, lw=2, color="#1565C0", label=f"Ensemble (PR-AUC={prauc:.3f})")
    ax.axvline(rec[(np.abs(th - thr)).argmin() if len(th) else 0],
               color="red", ls="--", lw=1, label=f"Threshold={thr:.2f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve.png", dpi=150)
    plt.close()

    # ── ROC curve ────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_te, p_blend)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, color="#1565C0", label=f"ROC-AUC={roc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close()

    # ── Confusion matrix ─────────────────────────────────────────────────
    cm  = confusion_matrix(y_te, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Benign", "Attack"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion.png", dpi=150)
    plt.close()

    # ── Score distributions ───────────────────────────────────────────────
    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.kdeplot(p_blend[y_te == 0], ax=ax, label="Benign",
                    fill=True, alpha=0.4, color="#1E88E5")
        sns.kdeplot(p_blend[y_te == 1], ax=ax, label="Attack",
                    fill=True, alpha=0.4, color="#E53935")
        ax.axvline(thr, color="black", ls="--", lw=1.5,
                   label=f"Threshold={thr:.2f}")
        ax.set_xlabel("Attack probability score")
        ax.set_title("Score distributions")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "score_distributions.png", dpi=150)
        plt.close()
    except Exception:
        pass

    # ── Per-attack breakdown ──────────────────────────────────────────────
    attack_results = {}
    if tags is not None:
        print(f"\n  {'Tag':20s}  {'N':>8}  {'Detected':>10}  {'Rate':>7}")
        print("  " + "-" * 53)
        for tag in sorted(set(tags)):
            mask = (tags == tag)
            n    = mask.sum()
            if n == 0: continue
            if tag == "benign":
                fp   = preds[mask].sum()
                rate = fp / n * 100
                ok   = "✓" if rate < 5 else "✗"
                print(f"  {'benign (FPR)':20s}  {n:>8,}  {'FP='+str(fp):>10}  "
                      f"{rate:>6.1f}% {ok}")
                attack_results["benign_fpr"] = round(float(rate), 2)
            else:
                det = int(preds[mask & (y_te == 1)].sum())
                tot = int((y_te[mask] == 1).sum())
                rate = det / tot * 100 if tot > 0 else 0.0
                ok   = "✓" if rate >= 70 else "✗"
                print(f"  {tag:20s}  {n:>8,}  {det:>6,}/{tot:<5,}  "
                      f"{rate:>6.1f}% {ok}")
                attack_results[tag] = {"detected": det, "total": tot,
                                       "rate": round(rate, 2)}

    # ── Save report ───────────────────────────────────────────────────────
    report = {
        "roc_auc":        round(roc, 4),
        "pr_auc":         round(prauc, 4),
        "f1_macro":       round(f1m, 4),
        "threshold":      thr,
        "n_test":         len(X_te),
        "attack_frac":    round(float(y_te.mean()), 4),
        "per_attack":     attack_results,
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[eval] Results saved to {out_dir}")
    print(f"  PR-AUC={prauc:.4f}  ROC-AUC={roc:.4f}  F1={f1m:.4f}")


if __name__ == "__main__":
    main()
