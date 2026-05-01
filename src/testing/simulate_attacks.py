#!/usr/bin/env python3
"""
simulate_attacks.py  —  Evaluate Stage A model on synthetic NetFlow scenarios

Generates realistic synthetic flow records for:
  - Normal internet traffic  (HTTPS, DNS, HTTP, SMTP, mixed)
  - SYN flood               (high rate, S0 state, small packets, port 80)
  - UDP flood               (high rate, large random packets)
  - DNS amplification       (low orig_bytes, very high resp_bytes, port 53)
  - TFTP amplification      (UDP port 69, large responses)
  - Port scan               (many unique dst_ports, low rate, S0 state)
  - SlowLoris               (low rate TCP, established connections, very long)
  - NTP amplification       (UDP port 123, high byte_ratio)
  - Flash crowd             (legitimate burst — should NOT trigger false alarm)

Each scenario generates flow-level records that are fed through the same
feature extraction code used in build_sequences_v2.py, then scored by the model.

This tests the model on traffic patterns it has never seen before (new IPs,
new timing, new prefix — no overlap with training data).

Usage:
    python simulate_attacks.py \\
        --model-dir  models/stage_a \\
        --out        results/simulation
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ─────────────────────────────────────────────────────────────────────────────
# Import feature extraction from build_sequences.py
# ─────────────────────────────────────────────────────────────────────────────

# Try the three most common locations — avoids fragile relative-path hacks
_BUILD_PATHS = [
    Path(__file__).resolve().parent.parent / "dataset_preprocessing" / "build",
    Path(__file__).resolve().parent.parent.parent / "src" / "dataset_preprocessing" / "build",
    Path("src") / "dataset_preprocessing" / "build",
]
for _p in _BUILD_PATHS:
    if _p.exists():
        sys.path.insert(0, str(_p))
        break

try:
    from build_sequences import (
        compute_window_features, build_feature_vector,
        WINDOW_SIZES, FEATURE_DIM, N_FEAT_PER_WINDOW, ALL_FEATURE_NAMES,
    )
    print("[ok] Imported feature extractor from build_sequences.py")
except ImportError as e:
    sys.exit(f"[fatal] Cannot import build_sequences.py — check your PYTHONPATH. {e}")

WINDOW_PREFIXES = ["w2s", "w10s", "w60s"]
RATE_KEYWORDS   = ["pkt_rate", "byte_rate", "flow_rate", "byte_ratio",
                   "avg_pkt_size", "H_src_ip", "H_dst_port", "H_src_port",
                   "H_flow_bytes"]
FRAC_KEYWORDS   = ["frac_", "ratio", "efficiency", "concentration",
                   "inbound_frac", "small_flow_frac", "large_flow_frac",
                   "frac_zero_resp"]


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic flow generators
# ─────────────────────────────────────────────────────────────────────────────

def _rng(seed=None):
    return np.random.RandomState(seed)


def make_flows(n: int, ts_start: float, duration: float, rng,
               proto="tcp", orig_bytes_range=(100, 5000),
               resp_bytes_range=(100, 5000),
               orig_pkts_range=(1, 50),
               dst_port=443, src_port_range=(1024, 65535),
               n_src_ips=100, conn_state="SF",
               flow_dur_range=(0.1, 2.0)) -> pd.DataFrame:
    """Generic flow generator."""
    ts = np.sort(rng.uniform(ts_start, ts_start + duration, n))
    return pd.DataFrame({
        "ts":         ts,
        "proto_s":    proto,
        "conn_state": conn_state,
        "orig_bytes": rng.randint(*orig_bytes_range, n).astype(float),
        "resp_bytes": rng.randint(*resp_bytes_range, n).astype(float),
        "orig_pkts":  rng.randint(*orig_pkts_range,  n).astype(float),
        "resp_pkts":  rng.randint(1, 10,              n).astype(float),
        "dst_port":   np.full(n, dst_port, dtype=np.int64),
        "src_port":   rng.randint(*src_port_range,    n).astype(np.int64),
        # src_ip_hash: n_src_ips unique sources
        "src_ip_hash": rng.randint(0, n_src_ips, n).astype(np.int64),
        "duration":   rng.uniform(*flow_dur_range, n),
    })


def scenario_normal(n_flows=800, seed=1) -> pd.DataFrame:
    """
    Mixed normal internet traffic.
    HTTPS (443), HTTP (80), DNS (53), SMTP (25) from many source IPs.
    Balanced in/out bytes, varied packet sizes, clean SF close.
    """
    rng = _rng(seed)
    parts = []
    ts = 1_700_000_000.0

    # HTTPS bulk transfers
    parts.append(make_flows(
        int(n_flows * 0.4), ts, 120, rng, proto="tcp",
        orig_bytes_range=(500, 8000), resp_bytes_range=(1000, 50000),
        orig_pkts_range=(5, 80), dst_port=443,
        n_src_ips=200, conn_state="SF"))

    # HTTP
    parts.append(make_flows(
        int(n_flows * 0.2), ts, 120, rng, proto="tcp",
        orig_bytes_range=(200, 3000), resp_bytes_range=(500, 20000),
        orig_pkts_range=(3, 40), dst_port=80,
        n_src_ips=200, conn_state="SF"))

    # DNS queries (small UDP, balanced)
    parts.append(make_flows(
        int(n_flows * 0.2), ts, 120, rng, proto="udp",
        orig_bytes_range=(30, 80), resp_bytes_range=(60, 300),
        orig_pkts_range=(1, 2), dst_port=53,
        n_src_ips=150, conn_state="SF"))

    # SMTP / misc TCP
    parts.append(make_flows(
        int(n_flows * 0.2), ts, 120, rng, proto="tcp",
        orig_bytes_range=(100, 2000), resp_bytes_range=(100, 2000),
        orig_pkts_range=(2, 20), dst_port=25,
        n_src_ips=80, conn_state="SF"))

    return pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)


def scenario_flash_crowd(n_flows=3000, seed=2) -> pd.DataFrame:
    """
    Legitimate traffic spike — e.g. news event / viral content.
    High flow rate, many sources, but: all SF (proper close),
    balanced bytes, port 443/80, normal packet sizes.
    This should NOT trigger a false alarm.
    """
    rng = _rng(seed)
    ts  = 1_700_000_000.0
    parts = []
    parts.append(make_flows(
        int(n_flows * 0.6), ts, 180, rng, proto="tcp",
        orig_bytes_range=(300, 5000), resp_bytes_range=(1000, 80000),
        orig_pkts_range=(3, 60), dst_port=443,
        n_src_ips=3000, conn_state="SF", flow_dur_range=(0.5, 5.0)))
    parts.append(make_flows(
        int(n_flows * 0.4), ts, 180, rng, proto="tcp",
        orig_bytes_range=(200, 3000), resp_bytes_range=(500, 30000),
        orig_pkts_range=(2, 40), dst_port=80,
        n_src_ips=3000, conn_state="SF", flow_dur_range=(0.3, 3.0)))
    return pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)


def scenario_syn_flood(n_flows=200000, seed=3) -> pd.DataFrame:
    """
    SYN flood: many sources, TCP port 80, tiny packets (40-60 bytes),
    S0 state (SYN sent, no reply), near-zero resp_bytes.
    """
    rng = _rng(seed)
    ts  = 1_700_000_000.0
    return make_flows(
        n_flows * 3, ts, 180, rng, proto="tcp",
        orig_bytes_range=(40, 64), resp_bytes_range=(0, 2),
        orig_pkts_range=(1, 2), dst_port=80,
        n_src_ips=5000, conn_state="S0",
        flow_dur_range=(0.001, 0.01))


def scenario_udp_flood(n_flows=200000, seed=4) -> pd.DataFrame:
    """
    UDP flood: single destination port, high rate, random packet sizes.
    """
    rng = _rng(seed)
    ts  = 1_700_000_000.0
    return make_flows(
        n_flows * 3, ts, 180, rng, proto="udp",
        orig_bytes_range=(500, 1500), resp_bytes_range=(0, 2),
        orig_pkts_range=(1, 5), dst_port=9999,
        n_src_ips=2000, conn_state="S0",
        flow_dur_range=(0.0001, 0.001))


def scenario_dns_amplification(n_flows=150000, seed=5) -> pd.DataFrame:
    """
    DNS amplification: attacker sends tiny UDP queries to port 53,
    victim gets massive responses.
    byte_ratio = resp/orig ≈ 30-100x. High port concentration (53).
    """
    rng = _rng(seed)
    ts  = 1_700_000_000.0
    # Tiny queries → huge responses
    df = make_flows(
        n_flows * 3, ts, 180, rng, proto="udp",
        orig_bytes_range=(30, 50), resp_bytes_range=(1500, 4000),
        orig_pkts_range=(1, 2), dst_port=53,
        n_src_ips=50,   # few reflection sources
        conn_state="SF", flow_dur_range=(0.001, 0.05))
    return df


def scenario_ntp_amplification(n_flows=150000, seed=6) -> pd.DataFrame:
    """
    NTP amplification: UDP port 123, very high byte_ratio (monlist response).
    """
    rng = _rng(seed)
    ts  = 1_700_000_000.0
    return make_flows(
        n_flows * 3, ts, 180, rng, proto="udp",
        orig_bytes_range=(8, 48), resp_bytes_range=(2000, 8000),
        orig_pkts_range=(1, 2), dst_port=123,
        n_src_ips=30,
        conn_state="SF", flow_dur_range=(0.001, 0.02))


def scenario_port_scan(n_flows=150000, seed=7) -> pd.DataFrame:
    """
    Port scan: single source IP, many unique destination ports,
    S0 state (SYN, no reply), tiny packets.
    """
    rng = _rng(seed)
    ts  = 1_700_000_000.0
    # One source, many ports
    df = make_flows(
        n_flows, ts, 120, rng, proto="tcp",
        orig_bytes_range=(40, 60), resp_bytes_range=(0, 2),
        orig_pkts_range=(1, 2), dst_port=80,  # will override below
        n_src_ips=1, conn_state="S0",
        flow_dur_range=(0.0001, 0.005))
    # Assign sequential destination ports (port scan pattern)
    df["dst_port"] = (np.arange(len(df)) % 65535).astype(np.int64)
    return df


def scenario_slowloris(n_flows=5000, seed=8) -> pd.DataFrame:
    """
    SlowLoris: low flow rate, TCP port 80, established connections kept open,
    very long duration, tiny data rate.
    """
    rng = _rng(seed)
    ts  = 1_700_000_000.0
    # Spread over 600s so the 60s long window captures the pattern
    return make_flows(
        n_flows * 5, ts, 600, rng, proto="tcp",
        orig_bytes_range=(50, 200), resp_bytes_range=(2, 80),
        orig_pkts_range=(1, 3), dst_port=80,
        n_src_ips=200, conn_state="S1",   # established but no close
        flow_dur_range=(30.0, 180.0))     # very long connections


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction for a scenario
# ─────────────────────────────────────────────────────────────────────────────

def extract_features_for_scenario(df: pd.DataFrame, stride: float = 2.0) -> np.ndarray:
    """
    Slide a time grid over the scenario flows and extract feature vectors.
    Returns array of shape (n_samples, FEATURE_DIM).
    """
    df = df.sort_values("ts").reset_index(drop=True)
    ts_arr = df["ts"].to_numpy(np.float64)
    if ts_arr.size == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    max_W   = max(WINDOW_SIZES)
    t_start = ts_arr[0]  + max_W
    t_end   = ts_arr[-1]
    if t_start >= t_end:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    samples = []
    t = t_start
    while t <= t_end:
        feat = build_feature_vector(ts_arr, df, t, WINDOW_SIZES)
        if feat.sum() > 0:
            samples.append(feat)
        t += stride

    return np.array(samples, dtype=np.float32) if samples else \
           np.zeros((0, FEATURE_DIM), dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering (must match train_stage_a.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(X: np.ndarray, feat_cols: list) -> tuple:
    """
    EXACT mirror of train_stage_a.py::engineer_features().
    Returns (X_engineered, all_cols) — same output type as the training function.
    """
    col_idx   = {c: i for i, c in enumerate(feat_cols)}
    new_feats = []
    new_names = []

    # A. Rate acceleration: w2s - w60s (normalised)
    for base in ["pkt_rate", "byte_rate", "flow_rate"]:
        c2  = f"w2s_{base}"
        c60 = f"w60s_{base}"
        if c2 in col_idx and c60 in col_idx:
            v2  = X[:, col_idx[c2]]
            v60 = X[:, col_idx[c60]]
            new_feats.append((v2 - v60) / (v60 + 1.0))
            new_names.append(f"accel_{base}")

    # B. Temporal std across windows
    for base in ["byte_rate", "pkt_rate", "H_src_ip", "syn_frac"]:
        cols = [f"{p}_{base}" for p in WINDOW_PREFIXES]
        if all(c in col_idx for c in cols):
            stack = np.stack([X[:, col_idx[c]] for c in cols], axis=1)
            new_feats.append(stack.std(axis=1))
            new_names.append(f"tw_std_{base}")

    # C. Protocol purity per window
    for p in WINDOW_PREFIXES:
        cols = [f"{p}_frac_tcp", f"{p}_frac_udp", f"{p}_frac_other"]
        if all(c in col_idx for c in cols):
            stack = np.stack([X[:, col_idx[c]] for c in cols], axis=1)
            new_feats.append(stack.max(axis=1))
            new_names.append(f"{p}_proto_purity")

    # D. Log1p of rate / byte features
    for p in WINDOW_PREFIXES:
        for base in ["byte_rate", "pkt_rate", "byte_ratio", "avg_pkt_size"]:
            c = f"{p}_{base}"
            if c in col_idx:
                new_feats.append(np.log1p(X[:, col_idx[c]]))
                new_names.append(f"log_{c}")

    # E. SYN efficiency × log(byte_rate)
    for p in WINDOW_PREFIXES:
        cs = f"{p}_syn_efficiency"
        cb = f"{p}_byte_rate"
        if cs in col_idx and cb in col_idx:
            new_feats.append(X[:, col_idx[cs]] * np.log1p(X[:, col_idx[cb]]))
            new_names.append(f"{p}_syn_x_lograte")

    # F. Amplification score: byte_ratio × dns_frac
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
        X_out    = X
        all_cols = feat_cols

    return X_out, all_cols


def normalise_batch(X: np.ndarray, all_cols: list, rate_idx: list,
                    qt: "QuantileTransformer") -> np.ndarray:
    """
    Apply pre-fitted QuantileTransformer to a batch.
    The qt MUST be fitted externally on the union of all scenario batches
    so that relative separation between benign and attack is preserved.
    (In training, QT is fit on train data which contains BOTH classes.)
    """
    X_out = X.copy().astype(np.float64)

    # Clip fractions to [0,1]
    frac_idx = [i for i, c in enumerate(all_cols)
                if any(kw in c for kw in FRAC_KEYWORDS)
                or any(c.endswith(s) for s in
                       ["_syn_frac", "_rst_frac", "_sf_frac",
                        "_syn_efficiency", "_dns_frac"])]
    if frac_idx:
        X_out[:, frac_idx] = np.clip(X_out[:, frac_idx], 0.0, 1.0)

    # Clip byte_ratio (same as clean() in train_stage_a.py)
    ratio_idx = [i for i, c in enumerate(all_cols) if "byte_ratio" in c]
    if ratio_idx:
        X_out[:, ratio_idx] = np.clip(X_out[:, ratio_idx], 0.0, 500.0)

    X_out = np.nan_to_num(X_out, nan=0.0, posinf=0.0, neginf=0.0)

    valid_ri = [i for i in rate_idx if i < X_out.shape[1]]
    if valid_ri:
        X_out[:, valid_ri] = qt.transform(X_out[:, valid_ri])

    return X_out.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Score a scenario and return detection stats
# ─────────────────────────────────────────────────────────────────────────────

def score_scenario_from_X(name: str, X_norm: np.ndarray, eng_cols: list,
                           all_cols: list, mdl_xgb, mdl_lgb, blend_w,
                           threshold: float, debug_features: bool = True) -> dict:
    """
    Score a pre-normalised feature matrix against the ensemble.
    Separated from feature extraction so all scenarios share the same QT.
    """
    try:
        if X_norm.shape[0] == 0:
            print(f"[warn] {name}: no feature vectors")
            return {"name": name, "n_samples": 0, "detection_rate": 0.0,
                    "mean_score": 0.0, "max_score": 0.0, "verdict": "NO DATA",
                    "scores": []}

        # Align to model column order (pad zeros for any missing columns)
        df_inf = pd.DataFrame(X_norm, columns=eng_cols[:X_norm.shape[1]])
        for c in all_cols:
            if c not in df_inf.columns:
                df_inf[c] = 0.0
        df_inf = df_inf[all_cols]

        p_xgb  = mdl_xgb.predict_proba(df_inf.values)[:, 1]
        p_lgb  = mdl_lgb.predict_proba(df_inf)[:, 1]
        scores = blend_w[0] * p_xgb + blend_w[1] * p_lgb

        detected   = float((scores >= threshold).mean())
        mean_score = float(scores.mean())
        max_score  = float(scores.max())
        n_samples  = len(scores)

        verdict = "ATTACK DETECTED" if detected > 0.5 else \
                  ("SUSPICIOUS"    if mean_score > 0.3 else "CLEAN")

        print(f"\n  {name}")
        print(f"    Samples       : {n_samples}")
        print(f"    Detection rate: {detected*100:.1f}%  (windows above threshold={threshold:.3f})")
        print(f"    Mean score    : {mean_score:.3f}   Max: {max_score:.3f}")
        print(f"    Verdict       : {verdict}")

        # Show key feature values (post-normalisation) for debugging
        if debug_features:
            col_idx = {c: i for i, c in enumerate(eng_cols)}
            debug_cols = [
                "w60s_sf_frac", "w60s_syn_frac", "w60s_syn_efficiency",
                "w60s_small_flow_frac", "w60s_frac_tcp", "w60s_frac_udp",
                "w60s_dns_frac", "tw_std_syn_frac",
            ]
            vals = {c: X_norm[:, col_idx[c]].mean() for c in debug_cols if c in col_idx}
            print(f"    Key features (mean, post-norm):")
            for c, v in vals.items():
                print(f"      {c:35s} {v:.4f}")

        return {
            "name": name, "n_samples": n_samples,
            "detection_rate": detected,
            "mean_score": mean_score, "max_score": max_score,
            "verdict": verdict, "scores": scores.tolist(),
        }

    except Exception as e:
        print(f"[ERROR] {name}: {e}")
        import traceback; traceback.print_exc()
        return {"name": name, "n_samples": 0, "detection_rate": 0.0,
                "mean_score": 0.0, "max_score": 0.0, "verdict": "ERROR",
                "scores": []}

# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(results: list, threshold: float, out_dir: Path):
    # Bar chart: detection rate per scenario
    names = [r["name"] for r in results if r["n_samples"] > 0]
    rates = [r["detection_rate"] * 100 for r in results if r["n_samples"] > 0]

    colours = []
    for r in results:
        if r["n_samples"] == 0:
            continue
        if "normal" in r["name"].lower() or "flash" in r["name"].lower():
            colours.append("#1E88E5")   # blue = should be low
        else:
            colours.append("#E53935")   # red = should be high

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(names, rates, color=colours)
    ax.axhline(50, color="black", ls="--", lw=1.5, label="50% threshold")
    ax.set_ylabel("Windows flagged as attack (%)")
    ax.set_title("Simulated scenario detection rates\n"
                 "(blue = should be low / false positive; red = should be high / true positive)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    for bar, v in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2,
                min(v + 2, 100), f"{v:.0f}%",
                ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "scenario_detection_rates.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    # Score distribution per scenario (violin)
    score_data = []
    for r in results:
        if r["n_samples"] > 0 and r.get("scores"):
            for s in r["scores"]:
                score_data.append({"scenario": r["name"], "score": s})
    if score_data:
        df_scores = pd.DataFrame(score_data)
        fig, ax = plt.subplots(figsize=(13, 5))
        sns.violinplot(data=df_scores, x="scenario", y="score",
                       palette=["#1E88E5" if "normal" in n.lower() or "flash" in n.lower()
                                else "#E53935"
                                for n in df_scores["scenario"].unique()],
                       ax=ax, cut=0)
        ax.axhline(threshold, color="black", ls="--", lw=1.5,
                   label=f"Threshold={threshold:.2f}")
        ax.set_ylabel("Attack probability score")
        ax.set_title("Score distributions by scenario")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / "scenario_score_distributions.png",
                    dpi=150, bbox_inches="tight")
        plt.close()

    print(f"\n[plots] Saved to {out_dir}")



# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import warnings as _w
    _w.filterwarnings("ignore", category=FutureWarning, module="seaborn")
    from sklearn.preprocessing import QuantileTransformer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True,
                    help="models/stage_a  (output of train_stage_a.py)")
    ap.add_argument("--out", default="results/simulation")
    ap.add_argument("--stride", type=float, default=2.0,
                    help="Seconds between feature samples (default 2s)")
    ap.add_argument("--debug", action="store_true", default=True,
                    help="Print per-scenario feature-level debug info")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    out_dir   = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model artefacts ──────────────────────────────────────────────
    print("[load] Loading model artefacts ...")
    with open(model_dir / "xgb_model.pkl",  "rb") as f: mdl_xgb = pickle.load(f)
    with open(model_dir / "lgb_model.pkl",  "rb") as f: mdl_lgb = pickle.load(f)
    with open(model_dir / "scaler.pkl",     "rb") as f: scaler_info = pickle.load(f)
    with open(model_dir / "meta.json")          as f: meta = json.load(f)
    with open(model_dir / "feature_cols.json")  as f: all_cols = json.load(f)

    blend_w   = (meta["blend_weights"]["xgb"], meta["blend_weights"]["lgb"])
    threshold_trained = meta["best_threshold"]
    threshold = 0.5   # natural midpoint for generalisation testing
    rate_idx  = scaler_info["rate_idx"]

    print(f"[load] Blend: XGB={blend_w[0]:.2f}  LGB={blend_w[1]:.2f}")
    print(f"[load] Trained threshold: {threshold_trained:.3f}  (using 0.5 for simulation)")
    print(f"[load] Model trained on {meta['n_features']} features")

    # ── Define scenarios ──────────────────────────────────────────────────
    scenarios = [
        ("Normal traffic",      scenario_normal(),            False),
        ("Flash crowd",         scenario_flash_crowd(),       False),
        ("SYN flood",           scenario_syn_flood(),         True),
        ("UDP flood",           scenario_udp_flood(),         True),
        ("DNS amplification",   scenario_dns_amplification(), True),
        ("NTP amplification",   scenario_ntp_amplification(), True),
        ("Port scan",           scenario_port_scan(),         True),
        ("SlowLoris",           scenario_slowloris(),         True),
    ]

    # ── Phase 1: Extract features for ALL scenarios (no normalisation yet)
    print("[feat] Extracting features for all scenarios ...")
    eng_data = []   # list of (name, X_eng, eng_cols, is_attack)
    for name, df_flows, is_attack in scenarios:
        X_raw = extract_features_for_scenario(df_flows, stride=args.stride)
        if X_raw.shape[0] == 0:
            print(f"[warn] {name}: no windows extracted — skipping")
            eng_data.append((name, np.zeros((0, len(all_cols))), all_cols, is_attack))
            continue
        X_eng, eng_cols = engineer_features(X_raw, ALL_FEATURE_NAMES)
        eng_data.append((name, X_eng, eng_cols, is_attack))

    # ── Phase 2: Normalise using trained QuantileTransformer ────────────────
    qt_trained = scaler_info["qt"]

    def _norm(X_eng, eng_cols):
        return normalise_batch(X_eng, eng_cols,
                               [i for i in rate_idx if i < X_eng.shape[1]],
                               qt_trained)

    # ── Phase 3: Score each scenario ─────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  SIMULATION RESULTS  (threshold={threshold:.3f})")
    print(f"  QT loaded from training scaler.pkl")
    print(f"{'='*60}")
    print(f"  Blue = should be benign | Red = should be attack")

    results = []
    for name, X_eng, eng_cols, is_attack in eng_data:
        if X_eng.shape[0] == 0:
            results.append({"name": name, "n_samples": 0, "detection_rate": 0.0,
                            "mean_score": 0.0, "max_score": 0.0, "verdict": "NO DATA",
                            "scores": [], "expected_attack": is_attack})
            continue
        X_norm = _norm(X_eng, eng_cols)
        r = score_scenario_from_X(
            name, X_norm, eng_cols, all_cols,
            mdl_xgb, mdl_lgb, blend_w, threshold,
            debug_features=args.debug,
        )
        r["expected_attack"] = is_attack
        results.append(r)

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  {'Scenario':<25} {'Expected':<10} {'Detected':<10} {'Result'}")
    print(f"  {'-'*55}")
    n_correct = 0
    for r in results:
        if r["n_samples"] == 0:
            continue
        expected   = "ATTACK"   if r["expected_attack"] else "BENIGN"
        detected   = "ATTACK"   if r["detection_rate"] > 0.5 else "BENIGN"
        correct    = (expected == detected)
        n_correct += int(correct)
        icon       = "OK" if correct else "XX"
        print(f"  {r['name']:<25} {expected:<10} {detected:<10} "
              f"{icon}  ({r['detection_rate']*100:.0f}% windows flagged)")

    valid = [r for r in results if r["n_samples"] > 0]
    print(f"\n  Overall: {n_correct}/{len(valid)} scenarios correctly classified")
    print(f"{'='*60}\n")

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_results([r for r in results if r["n_samples"] > 0], threshold, out_dir)

    # ── Save ──────────────────────────────────────────────────────────────
    for r in results:
        r.pop("scores", None)   # don't save raw score lists to JSON
    with open(out_dir / "simulation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] Results saved to {out_dir}")


if __name__ == "__main__":
    main()