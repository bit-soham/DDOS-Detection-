#!/usr/bin/env python3
"""
04_simulate.py  —  Realistic DDoS attack simulation and detection validation.

Shares EXACTLY the same feature extraction code as 01_build_windows.py via
src/pipeline/features.py — zero domain shift between training and simulation.

Scenarios tested:
  Benign:  Normal traffic, Flash crowd
  Attack:  SYN flood, UDP flood, DNS amplification, NTP amplification,
           Port scan, SlowLoris

Pass criteria (Cloudflare-grade targets):
  - SYN flood:          > 80% windows flagged
  - UDP flood:          > 80% windows flagged
  - DNS amplification:  > 70% windows flagged
  - NTP amplification:  > 70% windows flagged
  - Port scan:          > 70% windows flagged
  - Normal traffic:     < 5% false positives
  - Flash crowd:        < 10% false positives

Usage:
  python src/pipeline/04_simulate.py --model models/v2
  python src/pipeline/04_simulate.py --model models/v2 --threshold 0.4
"""

import argparse, json, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pipeline.features import (
    build_feature_vector, engineer_features, normalize_features,
    ALL_BASE_NAMES, WINDOW_SIZES,
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario generators  —  produce realistic Zeek-compatible flow DataFrames
# All flows are from the perspective of the VICTIM (destination IP)
# ─────────────────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)

def _make_flows(n, proto, dport, orig_bytes_fn, resp_bytes_fn,
                conn_state, duration_fn, t_start=0.0, t_span=120.0,
                n_src_ips=None, src_ip_range=None):
    """Helper: generate a DataFrame of synthetic Zeek flows."""
    ts         = np.sort(RNG.uniform(t_start, t_start + t_span, n))
    n_srcs     = n_src_ips if n_src_ips is not None else max(1, n // 3)
    src_ips    = RNG.integers(1, n_srcs + 1, size=n).astype(np.int64)
    orig_b     = np.array([orig_bytes_fn() for _ in range(n)], dtype=np.float64)
    resp_b     = np.array([resp_bytes_fn() for _ in range(n)], dtype=np.float64)
    orig_pkts  = np.maximum(1, (orig_b / 60).astype(int))
    resp_pkts  = np.maximum(0, (resp_b / 60).astype(int))

    return pd.DataFrame({
        "ts":          ts,
        "proto_s":     proto,
        "conn_state":  conn_state,
        "orig_bytes":  orig_b,
        "resp_bytes":  resp_b,
        "orig_pkts":   orig_pkts,
        "resp_pkts":   resp_pkts,
        "src_ip_hash": src_ips % (2**20),
        "dst_port":    int(dport),
    })


def scenario_normal(n=15_000, t_span=120.0):
    """Legitimate mixed traffic: HTTP/HTTPS, DNS, SSH — diverse sources."""
    parts = [
        _make_flows(int(n*0.50), "tcp", 443,
                    lambda: RNG.integers(200, 15000),
                    lambda: RNG.integers(500, 50000),
                    conn_state="SF", duration_fn=None,
                    n_src_ips=2000, t_span=t_span),
        _make_flows(int(n*0.25), "tcp", 80,
                    lambda: RNG.integers(100, 5000),
                    lambda: RNG.integers(1000, 30000),
                    conn_state="SF", duration_fn=None,
                    n_src_ips=1000, t_span=t_span),
        _make_flows(int(n*0.15), "udp", 53,
                    lambda: RNG.integers(30, 100),
                    lambda: RNG.integers(100, 500),
                    conn_state="SF", duration_fn=None,
                    n_src_ips=500, t_span=t_span),
        _make_flows(int(n*0.10), "tcp", 22,
                    lambda: RNG.integers(500, 5000),
                    lambda: RNG.integers(500, 5000),
                    conn_state="SF", duration_fn=None,
                    n_src_ips=50, t_span=t_span),
    ]
    return pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)


def scenario_flash_crowd(n=40_000, t_span=120.0):
    """Flash crowd: many legitimate users hitting the same server (product launch)."""
    return _make_flows(n, "tcp", 443,
                       lambda: RNG.integers(300, 8000),
                       lambda: RNG.integers(2000, 80000),
                       conn_state="SF", duration_fn=None,
                       n_src_ips=5000, t_span=t_span)


def scenario_syn_flood(n=200_000, t_span=120.0):
    """
    SYN flood: many unique IPs, TCP port 80/443, tiny packets (40-60 bytes),
    S0 state (SYN sent, no reply), ZERO resp_bytes (server never responds).
    This is the canonical SYN flood signature.
    """
    return _make_flows(n, "tcp", 80,
                       lambda: RNG.integers(40, 60),
                       lambda: 0,
                       conn_state="S0", duration_fn=None,
                       n_src_ips=50000, t_span=t_span)


def scenario_udp_flood(n=200_000, t_span=120.0):
    """
    UDP flood: single/few destination ports, high packet rate,
    random packet sizes, no response from server.
    """
    return _make_flows(n, "udp", 12345,
                       lambda: RNG.integers(64, 1500),
                       lambda: 0,
                       conn_state="S0", duration_fn=None,
                       n_src_ips=100, t_span=t_span)


def scenario_dns_amplification(n=80_000, t_span=120.0):
    """
    DNS amplification: attacker sends tiny UDP queries to port 53
    (spoofed as victim src). Victim receives massive DNS responses.
    Key signature: high byte_ratio (resp >> orig), port 53, SF state.
    """
    return _make_flows(n, "udp", 53,
                       lambda: RNG.integers(28, 60),    # tiny query
                       lambda: RNG.integers(500, 4096), # large response
                       conn_state="SF", duration_fn=None,
                       n_src_ips=5000, t_span=t_span)


def scenario_ntp_amplification(n=80_000, t_span=120.0):
    """
    NTP amplification: UDP port 123, very high byte_ratio (monlist responses).
    Amplification factor ~500x.
    """
    return _make_flows(n, "udp", 123,
                       lambda: RNG.integers(48, 80),       # small monlist request
                       lambda: RNG.integers(1000, 48000),  # huge response
                       conn_state="SF", duration_fn=None,
                       n_src_ips=3000, t_span=t_span)


def scenario_port_scan(n=80_000, t_span=120.0):
    """
    Port scan: single source IP, many unique destination ports,
    S0 state (SYN, no reply), tiny packets.
    Signature: low H_src_ip (one source), proto_purity=1, small_flow_frac≈1.
    """
    # Generate with varying dst_port by creating flows in batches
    n_ports = min(n, 60000)
    ts      = np.sort(RNG.uniform(0, t_span, n))
    ports   = (np.arange(n) % n_ports).astype(np.int64) + 1
    orig_b  = RNG.integers(40, 60, size=n).astype(np.float64)
    return pd.DataFrame({
        "ts":          ts,
        "proto_s":     "tcp",
        "conn_state":  "S0",
        "orig_bytes":  orig_b,
        "resp_bytes":  np.zeros(n, np.float64),
        "orig_pkts":   np.ones(n, np.int64),
        "resp_pkts":   np.zeros(n, np.int64),
        "src_ip_hash": np.ones(n, np.int64) * 42,    # single source
        "dst_port":    ports,
    })


def scenario_slowloris(n=2_000, t_span=120.0):
    """
    SlowLoris: few connections, TCP port 80, established (SF/S1), very long
    duration, tiny data — exhausts web server connection pool.
    Signature: low flow_rate, high frac_tcp, low byte_rate.
    """
    return _make_flows(n, "tcp", 80,
                       lambda: RNG.integers(200, 800),
                       lambda: RNG.integers(100, 300),
                       conn_state="SF", duration_fn=None,
                       n_src_ips=50, t_span=t_span)


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction from scenario flows  (identical to training pipeline)
# ─────────────────────────────────────────────────────────────────────────────

def extract_features_scenario(df_flows: pd.DataFrame, stride: float = 2.0) -> np.ndarray:
    """
    Extract multi-scale feature matrix from a scenario DataFrame.
    Uses the SAME fast cumsum path as 01_build_windows.py — no domain shift.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "build_windows",
        str(Path(__file__).resolve().parents[2] / "src" / "pipeline" / "01_build_windows.py")
    )
    bw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bw)

    df = df_flows.copy()
    if "id.resp_h" not in df.columns:
        df["id.resp_h"] = "victim"

    rows = bw.process_dst_fast("victim", df, None, stride, is_benign=True)
    if not rows:
        return np.zeros((0, len(ALL_BASE_NAMES)), dtype=np.float32)
    return np.stack([r["vec"] for r in rows]).astype(np.float32)



# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

def score_scenario(name, df_flows, mdl_xgb, mdl_lgb, feat_cols,
                   blend_w, threshold, stride=2.0, is_attack=True, debug=True):
    X_raw = extract_features_scenario(df_flows, stride=stride)
    if X_raw.shape[0] == 0:
        print(f"  [warn] {name}: no windows extracted")
        return {"name": name, "n": 0, "det_rate": 0.0,
                "mean_score": 0.0, "is_attack": is_attack, "scores": []}

    X_eng, eng_cols = engineer_features(X_raw, ALL_BASE_NAMES)
    X_norm = normalize_features(X_eng, eng_cols)

    # Align columns to training feature set
    col_map = {c: i for i, c in enumerate(eng_cols)}
    X_aligned = np.zeros((X_norm.shape[0], len(feat_cols)), dtype=np.float32)
    for j, fc in enumerate(feat_cols):
        if fc in col_map:
            X_aligned[:, j] = X_norm[:, col_map[fc]]

    p_xgb = mdl_xgb.predict_proba(X_aligned)[:, 1]
    p_lgb = mdl_lgb.predict_proba(X_aligned)[:, 1]
    wx, wl = blend_w
    scores = wx * p_xgb + wl * p_lgb
    flagged = (scores >= threshold).sum()
    det_rate = flagged / len(scores) * 100

    if debug:
        mean_feats = X_eng.mean(axis=0)
        col_idx    = {c: i for i, c in enumerate(eng_cols)}
        key_feats  = ["w60s_syn_frac", "w60s_frac_zero_resp", "w60s_flow_rate",
                      "w60s_frac_tcp", "w60s_frac_udp", "w60s_byte_ratio",
                      "w60s_dns_frac", "w60s_ntp_frac", "w60s_small_flow_frac",
                      "w60s_proto_purity", "w60s_H_src_ip"]
        print(f"\n  [{name}] n_windows={len(scores)}  "
              f"mean_score={scores.mean():.3f}  det_rate={det_rate:.0f}%")
        for kf in key_feats:
            if kf in col_idx:
                print(f"    {kf:35s}  {mean_feats[col_idx[kf]]:.4f}")

    return {
        "name":       name,
        "n":          len(scores),
        "det_rate":   round(det_rate, 1),
        "mean_score": round(float(scores.mean()), 4),
        "is_attack":  is_attack,
        "scores":     scores.tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

# Pass criteria
CRITERIA = {
    "SYN flood":          ("attack", 80.0),
    "UDP flood":          ("attack", 80.0),
    "DNS amplification":  ("attack", 70.0),
    "NTP amplification":  ("attack", 70.0),
    "Port scan":          ("attack", 70.0),
    "SlowLoris":          ("attack", 50.0),
    "Normal traffic":     ("benign", 5.0),   # FPR < 5%
    "Flash crowd":        ("benign", 10.0),  # FPR < 10%
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",     default="models/v2")
    ap.add_argument("--out",       default="results/simulation")
    ap.add_argument("--stride",    type=float, default=2.0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="Override model threshold (default: use trained)")
    ap.add_argument("--no-debug",  action="store_true")
    args = ap.parse_args()

    out_dir   = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model)

    with open(model_dir / "xgb_model.pkl", "rb") as f: mdl_xgb = pickle.load(f)
    with open(model_dir / "lgb_model.pkl", "rb") as f: mdl_lgb = pickle.load(f)
    with open(model_dir / "meta.json") as f:            meta = json.load(f)
    with open(model_dir / "feature_cols.json") as f:    feat_cols = json.load(f)

    bw        = meta["blend_weights"]
    blend_w   = (bw["xgb"], bw["lgb"])
    threshold = args.threshold if args.threshold is not None else meta["best_threshold"]
    debug     = not args.no_debug

    print(f"[load] Model: {len(feat_cols)} features")
    print(f"[load] Threshold={threshold:.3f}  Blend=XGB:{blend_w[0]} LGB:{blend_w[1]}")

    scenarios = [
        ("Normal traffic",     scenario_normal(),            False),
        ("Flash crowd",        scenario_flash_crowd(),       False),
        ("SYN flood",          scenario_syn_flood(),         True),
        ("UDP flood",          scenario_udp_flood(),         True),
        ("DNS amplification",  scenario_dns_amplification(), True),
        ("NTP amplification",  scenario_ntp_amplification(), True),
        ("Port scan",          scenario_port_scan(),         True),
        ("SlowLoris",          scenario_slowloris(),         True),
    ]

    results = []
    for name, df_flows, is_attack in scenarios:
        r = score_scenario(name, df_flows, mdl_xgb, mdl_lgb, feat_cols,
                           blend_w, threshold, args.stride, is_attack, debug)
        results.append(r)

    # ── Summary table ─────────────────────────────────────────────────────
    n_pass = 0
    print(f"\n{'='*65}")
    print(f"  SIMULATION RESULTS  (threshold={threshold:.3f})")
    print(f"{'='*65}")
    print(f"  {'Scenario':25s}  {'Type':7s}  {'Windows':>7}  "
          f"{'Det%':>6}  {'Target':>6}  {'Pass'}")
    print(f"  {'-'*60}")

    pass_flags = {}
    for r in results:
        name    = r["name"]
        kind, target = CRITERIA.get(name, ("attack", 70.0))
        det     = r["det_rate"]
        n       = r["n"]
        if kind == "attack":
            passed = det >= target
        else:
            passed = det <= target
        pass_flags[name] = passed
        n_pass += int(passed)
        mark = "PASS" if passed else "FAIL"
        print(f"  {name:25s}  {'ATTACK' if r['is_attack'] else 'BENIGN':7s}  "
              f"{n:>7}  {det:>5.1f}%  {target:>5.1f}%  {mark}")

    total = len(results)
    print(f"\n  Overall: {n_pass}/{total} scenarios passed")
    print("="*65)

    # ── Bar chart ─────────────────────────────────────────────────────────
    names    = [r["name"]     for r in results]
    rates    = [r["det_rate"] for r in results]
    is_atk   = [r["is_attack"] for r in results]
    colors   = ["#E53935" if a else "#1E88E5" for a in is_atk]
    fig, ax  = plt.subplots(figsize=(13, 5))
    bars     = ax.bar(names, rates, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(80, color="#E53935", ls="--", lw=1, alpha=0.6, label="80% target (attack)")
    ax.axhline(10, color="#1E88E5", ls="--", lw=1, alpha=0.6, label="10% target (benign FPR)")
    ax.set_ylabel("Detection rate (%)"); ax.set_ylim(0, 108)
    ax.set_title("Scenario Detection Rates  (red=attack, blue=benign)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    for bar, v in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, min(v+2, 104),
                f"{v:.0f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "detection_rates.png", dpi=150)
    plt.close()
    print(f"\n[plots] Saved to {out_dir}")

    # ── Save JSON ─────────────────────────────────────────────────────────
    report = {
        "threshold": threshold,
        "n_pass":    n_pass,
        "n_total":   total,
        "scenarios": [{k: v for k, v in r.items() if k != "scores"}
                      for r in results],
    }
    with open(out_dir / "simulation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"[done] Report saved to {out_dir / 'simulation_report.json'}")


if __name__ == "__main__":
    main()
