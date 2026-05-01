#!/usr/bin/env python3
"""
06_two_stage.py — Comprehensive two-stage DDoS detection simulation.

Scenarios grouped by what catches them:
  GROUP A — Benign (should NOT be flagged)
  GROUP B — Rule-detectable (Stage-1 catches, ML confirms)
  GROUP C — ML-only attacks (Stage-1 misses, Stage-2 must catch)
  GROUP D — Rule-evasion (attacker stays below thresholds, ML must catch)

Usage:
  python src/pipeline/06_two_stage.py --model models/v2_no_sf --s2-threshold 0.15
"""
import argparse, json, sys, importlib.util, warnings
import numpy as np, pandas as pd
import xgboost as xgb, lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from src.pipeline.features import engineer_features, normalize_features, ALL_BASE_NAMES

RNG = np.random.default_rng(42)

# ── Stage-1 rules ─────────────────────────────────────────────────────────────

def stage1_rules(X_eng, eng_cols):
    cm = {c: i for i, c in enumerate(eng_cols)}
    def f(n): return X_eng[:, cm[n]] if n in cm else np.zeros(len(X_eng))
    r_syn  = (f("w60s_syn_frac")      > 0.7) & (f("w60s_frac_zero_resp") > 0.7) & (f("w60s_flow_rate") > 50)
    r_udp  = (f("w60s_frac_udp")      > 0.9) & (f("w60s_frac_zero_resp") > 0.7) & (f("w60s_flow_rate") > 50)
    r_dns  = (f("w60s_dns_frac")      > 0.6) & (f("w60s_byte_ratio")     > 5)
    r_ntp  = (f("w60s_ntp_frac")      > 0.6) & (f("w60s_byte_ratio")     > 30)
    r_amp  = (f("w60s_frac_udp")      > 0.6) & (f("w60s_byte_ratio")     > 10)
    r_scan = (f("w60s_frac_zero_resp")> 0.9) & (f("w60s_H_src_ip")       < 0.5) & (f("w60s_flow_rate") > 30)
    r_gen  = (f("w60s_frac_zero_resp")> 0.85)& (f("w60s_flow_rate")      > 200) & (f("w60s_proto_purity") > 0.95)
    r_slow = (f("w60s_frac_tcp")      > 0.95)& (f("w60s_flow_rate")      < 30)  & (f("w60s_byte_rate") < 500)
    return r_syn | r_udp | r_dns | r_ntp | r_amp | r_scan | r_gen | r_slow

# ── Feature extraction ────────────────────────────────────────────────────────

def load_bw():
    spec = importlib.util.spec_from_file_location("bw", "src/pipeline/01_build_windows.py")
    bw = importlib.util.module_from_spec(spec); spec.loader.exec_module(bw)
    return bw

def extract(df, bw, stride=2.0):
    df = df.copy(); df["id.resp_h"] = "victim"
    rows = bw.process_dst_fast("victim", df, None, stride, is_benign=True)
    if not rows: return None, None, None
    X_raw           = np.stack([r["vec"] for r in rows]).astype(np.float32)
    X_eng, eng_cols = engineer_features(X_raw, ALL_BASE_NAMES)
    X_norm          = normalize_features(X_eng, eng_cols)
    return X_eng, X_norm, eng_cols

# ── Flow generator ────────────────────────────────────────────────────────────

def _flows(n, proto, dport, ob_fn, rb_fn, cs, n_srcs, t_span=120.0):
    ts   = np.sort(RNG.uniform(0, t_span, n))
    srcs = RNG.integers(1, n_srcs + 1, size=n)
    ob   = np.array([ob_fn() for _ in range(n)], dtype=float)
    rb   = np.array([rb_fn() for _ in range(n)], dtype=float)
    return pd.DataFrame({
        "ts": ts, "proto_s": proto, "conn_state": cs,
        "orig_bytes": ob, "resp_bytes": rb,
        "orig_pkts": np.maximum(1, (ob / 60).astype(int)),
        "resp_pkts": np.maximum(0, (rb / 60).astype(int)),
        "src_ip_hash": srcs % (2**20), "dst_port": int(dport),
    })

def _mix(atk, bg_frac=0.03, t_span=120.0):
    """Add small background SF/TCP so sf_frac > 0 (matches CIC victim windows)."""
    n_bg = max(30, int(len(atk) * bg_frac))
    bg   = _flows(n_bg, "tcp", 443,
                  lambda: RNG.integers(200, 2000),
                  lambda: RNG.integers(500, 8000), "SF", 500, t_span)
    return pd.concat([atk, bg], ignore_index=True).sort_values("ts").reset_index(drop=True)

# ── GROUP A: Benign scenarios ─────────────────────────────────────────────────

def _normal():
    """Typical enterprise: web, DNS, SSH, mixed sources."""
    parts = [
        _flows(7500, "tcp", 443, lambda: RNG.integers(200,15000),
               lambda: RNG.integers(500,50000), "SF", 2000),
        _flows(3000, "tcp", 80,  lambda: RNG.integers(100,5000),
               lambda: RNG.integers(1000,30000),"SF", 1000),
        _flows(2000, "udp", 53,  lambda: RNG.integers(30,100),
               lambda: RNG.integers(100,500),   "SF", 500),
        _flows(1000, "tcp", 22,  lambda: RNG.integers(500,5000),
               lambda: RNG.integers(500,5000),  "SF", 50),
    ]
    return pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)

def _flash_crowd():
    """Legitimate traffic spike — many users, many sources, all complete."""
    return _flows(40000, "tcp", 443, lambda: RNG.integers(300,8000),
                  lambda: RNG.integers(2000,80000), "SF", 5000)

def _video_stream():
    """High-bandwidth streaming — large resp_bytes but legitimate SF, many sources."""
    return _flows(8000, "tcp", 1935, lambda: RNG.integers(300,1000),
                  lambda: RNG.integers(50000,200000), "SF", 1000)

def _api_traffic():
    """High-rate API calls — fast, small, many diverse sources."""
    return _flows(20000, "tcp", 443, lambda: RNG.integers(100,400),
                  lambda: RNG.integers(200,2000), "SF", 3000)

# ── GROUP B: Rule-detectable attacks ─────────────────────────────────────────

def _syn_flood():
    """SYN flood: 3 IPs, S0 (no response), high rate."""
    return _mix(_flows(15000, "tcp", 80,
                       lambda: RNG.integers(40,60), lambda: 0, "S0", 1))

def _udp_flood():
    """Pure UDP flood: 3 IPs, no response."""
    return _mix(_flows(15000, "udp", 12345,
                       lambda: RNG.integers(64,1500), lambda: 0, "S0", 2))

def _dns_amp():
    """DNS amplification: port 53, high byte_ratio, few sources."""
    return _mix(_flows(8000, "udp", 53,
                       lambda: RNG.integers(28,45),
                       lambda: RNG.integers(3000,15000), "SF", 3), bg_frac=0.02)

def _ntp_amp():
    """NTP amplification: port 123, very high byte_ratio."""
    return _mix(_flows(8000, "udp", 123,
                       lambda: RNG.integers(48,80),
                       lambda: RNG.integers(5000,50000), "SF", 2), bg_frac=0.02)

# ── GROUP C: ML-only attacks (no rule signature) ──────────────────────────────

def _mssql_amp():
    """MSSQL amplification: UDP 1434, ~25 byte query → ~900 byte response."""
    return _mix(_flows(8000, "udp", 1434,
                       lambda: RNG.integers(20,30),
                       lambda: RNG.integers(400,1500), "SF", 3), bg_frac=0.02)

def _snmp_amp():
    """SNMP amplification: UDP 161, GetBulk → MIB dump (~43x)."""
    return _mix(_flows(8000, "udp", 161,
                       lambda: RNG.integers(60,80),
                       lambda: RNG.integers(2000,4000), "SF", 3), bg_frac=0.02)

def _ssdp_amp():
    """SSDP amplification: UDP 1900, M-SEARCH → UPnP response."""
    return _mix(_flows(8000, "udp", 1900,
                       lambda: RNG.integers(100,130),
                       lambda: RNG.integers(500,1200), "SF", 3), bg_frac=0.02)

def _portmap_amp():
    """PortMap amplification: UDP 111, DUMP → registered services list."""
    return _mix(_flows(8000, "udp", 111,
                       lambda: RNG.integers(44,56),
                       lambda: RNG.integers(1500,2500), "SF", 3), bg_frac=0.02)

def _ldap_amp():
    """LDAP amplification: UDP 389, search → directory dump (~51x)."""
    return _mix(_flows(6000, "udp", 389,
                       lambda: RNG.integers(60,80),
                       lambda: RNG.integers(2000,5000), "SF", 3), bg_frac=0.02)

def _netbios_amp():
    """NetBIOS amplification: UDP 137, NBSTAT → name table."""
    return _mix(_flows(8000, "udp", 137,
                       lambda: RNG.integers(44,56),
                       lambda: RNG.integers(200,400), "SF", 3), bg_frac=0.02)

def _tftp_amp():
    """TFTP amplification: UDP 69, RRQ → file data blocks (~67x)."""
    return _mix(_flows(8000, "udp", 69,
                       lambda: RNG.integers(40,56),
                       lambda: RNG.integers(2000,8000), "SF", 3), bg_frac=0.02)

def _udp_lag():
    """UDP-Lag: exhausts state tables, no responses, low-medium rate."""
    return _mix(_flows(10000, "udp", 40000,
                       lambda: RNG.integers(28,64), lambda: 0, "S0", 3), bg_frac=0.02)

def _webddos():
    """WebDDoS: HTTP GET flood, complete TCP connections (SF), 3 IPs, very high rate."""
    return _mix(_flows(25000, "tcp", 80,
                       lambda: RNG.integers(200,600),
                       lambda: RNG.integers(1000,5000), "SF", 3), bg_frac=0.02)

# ── GROUP D: Rule-evasion scenarios ──────────────────────────────────────────

def _slow_syn():
    """
    SYN flood throttled to 25 flows/sec — below rule threshold of 50.
    r_syn = flow_rate > 50 → FAILS.  ML must catch from feature combination.
    """
    atk = _flows(3000, "tcp", 80,
                 lambda: RNG.integers(40,60), lambda: 0, "S0", 1)
    return _mix(atk, bg_frac=0.05)

def _low_rate_dns():
    """
    DNS amp with byte_ratio ~4 (just below rule threshold of 5).
    r_dns = byte_ratio > 5 → FAILS.  ML must catch subtle amplification.
    """
    return _mix(_flows(5000, "udp", 53,
                       lambda: RNG.integers(40,60),
                       lambda: RNG.integers(160,240), "SF", 3), bg_frac=0.03)

def _mixed_proto_attack():
    """
    60% UDP flood + 40% TCP SYN — neither rule fires cleanly.
    r_udp = frac_udp > 0.9 → FAILS (only 0.6).
    r_syn = syn_frac > 0.7 → FAILS (only 0.4 of all flows).
    ML sees unusual protocol mix with zero-response pattern.
    """
    udp = _flows(9000, "udp", 12345,
                 lambda: RNG.integers(64,500), lambda: 0, "S0", 2)
    syn = _flows(6000, "tcp", 80,
                 lambda: RNG.integers(40,60), lambda: 0, "S0", 2)
    return _mix(pd.concat([udp, syn], ignore_index=True)
                  .sort_values("ts").reset_index(drop=True), bg_frac=0.03)

# ── Scenario registry ─────────────────────────────────────────────────────────

SCENARIOS = [
    # (name, df, group, target_type, target_pct)
    # GROUP A — Benign
    ("Normal traffic",      _normal(),          "A-Benign",   "benign",  5.0),
    ("Flash crowd",         _flash_crowd(),     "A-Benign",   "benign", 10.0),
    ("Video streaming",     _video_stream(),    "A-Benign",   "benign",  5.0),
    ("API traffic",         _api_traffic(),     "A-Benign",   "benign",  5.0),
    # GROUP B — Rule-detectable
    ("SYN flood",           _syn_flood(),       "B-Rules",    "attack", 80.0),
    ("UDP flood",           _udp_flood(),       "B-Rules",    "attack", 80.0),
    ("DNS amplification",   _dns_amp(),         "B-Rules",    "attack", 70.0),
    ("NTP amplification",   _ntp_amp(),         "B-Rules",    "attack", 70.0),
    # GROUP C — ML-only (no rule fires, ML must detect)
    ("MSSQL amplification", _mssql_amp(),       "C-ML-Only",  "attack", 60.0),
    ("SNMP amplification",  _snmp_amp(),        "C-ML-Only",  "attack", 60.0),
    ("SSDP amplification",  _ssdp_amp(),        "C-ML-Only",  "attack", 60.0),
    ("PortMap amplification",_portmap_amp(),    "C-ML-Only",  "attack", 60.0),
    ("LDAP amplification",  _ldap_amp(),        "C-ML-Only",  "attack", 60.0),
    ("NetBIOS amplification",_netbios_amp(),    "C-ML-Only",  "attack", 60.0),
    ("TFTP amplification",  _tftp_amp(),        "C-ML-Only",  "attack", 60.0),
    ("UDP-Lag",             _udp_lag(),         "C-ML-Only",  "attack", 60.0),
    ("WebDDoS",             _webddos(),         "C-ML-Only",  "attack", 60.0),
    # GROUP D — Rule-evasion (tests ML's unique value)
    ("Slow SYN (evasion)",  _slow_syn(),        "D-Evasion",  "attack", 50.0),
    ("Low-rate DNS (evasion)",_low_rate_dns(),  "D-Evasion",  "attack", 50.0),
    ("Mixed protocol (evasion)",_mixed_proto_attack(),"D-Evasion","attack",50.0),
]

GROUP_COLORS = {
    "A-Benign":  "#1f6feb",
    "B-Rules":   "#f0883e",
    "C-ML-Only": "#3fb950",
    "D-Evasion": "#d2a8ff",
}

# ── Scoring ───────────────────────────────────────────────────────────────────

def score_scenario(name, df, bw, bst_xgb, bst_lgb, feat_cols, blend_w, s2_thr, eng_cols_ref):
    X_eng, X_norm, eng_cols = extract(df, bw)
    if X_eng is None:
        print(f"  [{name}] no windows"); return None

    s1 = stage1_rules(X_eng, eng_cols)
    cm = {c: i for i, c in enumerate(eng_cols)}
    X_al = np.zeros((X_norm.shape[0], len(feat_cols)), np.float32)
    for j, fc in enumerate(feat_cols):
        if fc in cm: X_al[:, j] = X_norm[:, cm[fc]]

    wx, wl   = blend_w
    dm       = xgb.DMatrix(X_al, feature_names=feat_cols)
    p_xgb    = bst_xgb.predict(dm)
    p_lgb    = bst_lgb.predict(X_al)
    s2_sc    = wx * p_xgb + wl * p_lgb
    s2       = s2_sc >= s2_thr
    comb     = s1 | s2
    n        = len(comb)

    return {
        "name": name, "n": n,
        "s1_rate":   round(100 * s1.mean(), 1),
        "s2_rate":   round(100 * s2.mean(), 1),
        "comb_rate": round(100 * comb.mean(), 1),
        "mean_score": round(float(s2_sc.mean()), 4),
    }

# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(results, scenarios, s2_thr, out_dir):
    names  = [r["name"] for r in results]
    combs  = [r["comb_rate"] for r in results]
    s1s    = [r["s1_rate"] for r in results]
    s2s    = [r["s2_rate"] for r in results]
    groups = [s[2] for s in scenarios if s[0] in names]

    fig, ax = plt.subplots(figsize=(18, 9))
    fig.patch.set_facecolor("#0d1117"); ax.set_facecolor("#161b22")
    x = np.arange(len(names)); w = 0.26

    for xi, g, s1, s2, c in zip(x, groups, s1s, s2s, combs):
        col = GROUP_COLORS.get(g, "#8b949e")
        ax.bar(xi - w, s1, width=w, color="#f0883e", alpha=0.8)
        ax.bar(xi,     s2, width=w, color="#58a6ff", alpha=0.8)
        ax.bar(xi + w, c,  width=w, color=col,       alpha=0.9)
        ax.text(xi + w, c + 1.5, f"{c:.0f}%", ha="center", fontsize=8,
                color=col, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9, color="#8b949e")
    ax.set_ylim(0, 120); ax.set_ylabel("Detection Rate (%)", color="#8b949e")
    ax.set_title("Two-Stage Detection: All 13 CIC Attack Types + Benign + Rule-Evasion\n"
                 "(Stage-1=Rules  Stage-2=XGBoost+LGB  Combined=S1|S2)",
                 color="#e6edf3", fontsize=13, fontweight="bold")
    ax.axhline(70, color="#f85149", ls="--", lw=1.2, alpha=0.6)
    ax.axhline(10, color="#8b949e", ls=":",  lw=1.2, alpha=0.5)
    ax.grid(axis="y", alpha=0.12, color="#30363d")
    ax.tick_params(colors="#8b949e")
    for sp in ax.spines.values(): sp.set_edgecolor("#30363d")

    from matplotlib.patches import Patch
    legend_items = [
        Patch(color="#f0883e", label="Stage-1 Rules"),
        Patch(color="#58a6ff", label="Stage-2 XGB+LGB"),
        Patch(color=GROUP_COLORS["A-Benign"],  label="A: Benign (target <10%)"),
        Patch(color=GROUP_COLORS["B-Rules"],   label="B: Rule-detectable attacks"),
        Patch(color=GROUP_COLORS["C-ML-Only"], label="C: ML-only attacks (no rule)"),
        Patch(color=GROUP_COLORS["D-Evasion"], label="D: Rule-evasion attacks"),
    ]
    ax.legend(handles=legend_items, facecolor="#21262d", edgecolor="#30363d",
              labelcolor="#e6edf3", fontsize=9, loc="upper left")

    plt.tight_layout()
    out = out_dir / "two_stage_simulation.png"
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="#0d1117")
    plt.close(); print(f"\n[plot] {out}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",        default="models/v2_no_sf")
    ap.add_argument("--out",          default="results/two_stage")
    ap.add_argument("--threshold",    type=float, default=None)
    ap.add_argument("--s2-threshold", type=float, default=0.15)
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    md      = Path(args.model)
    with open(md / "meta.json") as f:         mmeta     = json.load(f)
    with open(md / "feature_cols.json") as f: feat_cols = json.load(f)

    bst_xgb = xgb.Booster(); bst_xgb.load_model(md / "xgb.json")
    bst_lgb = lgb.Booster(model_file=str(md / "lgb.txt"))
    wx, wl  = mmeta["blend_weights"]["xgb"], mmeta["blend_weights"]["lgb"]
    thr     = args.threshold or mmeta["best_threshold"]
    s2_thr  = args.s2_threshold
    bw      = load_bw()

    print(f"[load] {len(feat_cols)} features  CIC-thr={thr:.3f}  "
          f"sim-s2-thr={s2_thr:.3f}  blend=XGB:{wx} LGB:{wl}")
    print("[info] Testing all 13 CIC attack types + benign + rule-evasion\n")

    results = []
    cur_group = None
    for name, df, group, ttype, target in SCENARIOS:
        if group != cur_group:
            cur_group = group
            labels = {"A-Benign": "Benign — should NOT be flagged",
                      "B-Rules":  "Rule-detectable attacks",
                      "C-ML-Only":"ML-only attacks (no rule signature)",
                      "D-Evasion":"Rule-evasion (below thresholds)"}
            print(f"\n{'='*65}")
            print(f"  GROUP {group}: {labels.get(group,'')}")
            print(f"{'='*65}")

        r = score_scenario(name, df, bw, bst_xgb, bst_lgb,
                           feat_cols, (wx, wl), s2_thr, None)
        if r is None: continue

        passed = (r["comb_rate"] <= target) if ttype == "benign" else (r["comb_rate"] >= target)
        mark   = "PASS" if passed else "FAIL"
        print(f"  {name:28s}  S1={r['s1_rate']:>5.0f}%  S2={r['s2_rate']:>5.0f}%  "
              f"Comb={r['comb_rate']:>5.0f}%  ML={r['mean_score']:.3f}  {mark}")
        results.append({**r, "group": group, "ttype": ttype, "target": target,
                        "passed": passed})

    # Summary
    print(f"\n{'='*65}")
    print("  SUMMARY BY GROUP")
    print(f"{'='*65}")
    for grp in ["A-Benign", "B-Rules", "C-ML-Only", "D-Evasion"]:
        grp_r = [r for r in results if r["group"] == grp]
        n_pass = sum(r["passed"] for r in grp_r)
        print(f"  {grp:15s}: {n_pass}/{len(grp_r)} passed")

    total_pass = sum(r["passed"] for r in results)
    print(f"\n  OVERALL: {total_pass}/{len(results)} scenarios passed")
    print("="*65)

    plot_results(results, SCENARIOS, s2_thr, out_dir)
    serial_results = [
        {k: bool(v) if isinstance(v, (bool, np.bool_)) else
              int(v) if isinstance(v, (np.integer,)) else
              float(v) if isinstance(v, (np.floating,)) else v
         for k, v in r.items()}
        for r in results
    ]
    with open(out_dir / "two_stage_report.json", "w") as f:
        json.dump({"threshold": thr, "s2_threshold": s2_thr, "results": serial_results}, f, indent=2)
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
