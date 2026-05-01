"""
features.py  —  Single source of truth for DDoS feature extraction.

Shared by:
  01_build_windows.py  (training data generation)
  04_simulate.py       (simulation / evaluation)

Design principles (Cloudflare/Arbor methodology):
  - Rate features only (per second), NOT raw counts → scale-invariant
  - No port-entropy features (H_dst_port / port_concentration) → prevents
    overfitting to CIC's random-port artifact, generalizes to real floods
  - No QuantileTransformer → use log1p on rate/byte features so absolute
    values carry meaning across domain shift (training vs. simulation)
  - All fractions already in [0,1] → no scaling needed
  - Feature computation is a pure function of a pandas DataFrame slice
    (makes it trivially testable and reusable)

Per-window features (22 per window × 3 windows = 66 base):
  Volume      [0-4]   pkt_rate, byte_rate, flow_rate, avg_pkt_size, byte_ratio
  Protocol    [5-12]  frac_tcp, frac_udp, frac_other,
                      syn_frac, rst_frac, sf_frac, syn_efficiency, dns_frac
  Asymmetry   [13-15] frac_zero_resp, inbound_frac, small_flow_frac
  Amplif.     [16-17] large_flow_frac, ntp_frac
  Flood sig.  [18-21] proto_purity, udp_flood_sig, H_src_ip, H_flow_bytes

Engineered cross-window features (~28 extra):
  accel_{pkt,byte,flow}_rate   — short-term acceleration vs long-term baseline
  tw_std_{byte_rate,pkt_rate,syn_frac,H_src_ip}  — instability across scales
  log_w*s_{byte_rate,pkt_rate,byte_ratio,avg_pkt_size}  — log1p transform
  w*s_syn_x_lograte   — SYN efficiency × log(byte_rate) interaction
  w*s_amp_score       — byte_ratio × dns_frac

Total: ~94 features
"""

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

WINDOW_SIZES   = [2.0, 10.0, 60.0]
WINDOW_PREFIXES = [f"w{int(w)}s" for w in WINDOW_SIZES]   # w2s, w10s, w60s
MIN_FLOWS      = 3
N_BASE_PER_WIN = 22

SMALL_FLOW_THRESH = 100      # bytes — SYN/scan signature
LARGE_FLOW_THRESH = 10_000   # bytes — amplification response

# Zeek conn_state categories
SYN_STATES = {"S0", "S1", "SHR", "OTH"}
RST_STATES = {"RSTO", "RSTR", "RSTOS0", "RSTRH"}
SF_STATES  = {"SF", "S2", "S3"}

BASE_FEAT_NAMES = [
    # Volume
    "pkt_rate", "byte_rate", "flow_rate", "avg_pkt_size", "byte_ratio",
    # Protocol
    "frac_tcp", "frac_udp", "frac_other",
    "syn_frac", "rst_frac", "sf_frac", "syn_efficiency", "dns_frac",
    # Asymmetry / shape
    "frac_zero_resp", "inbound_frac", "small_flow_frac",
    # Amplification
    "large_flow_frac", "ntp_frac",
    # Flood signatures
    "proto_purity", "udp_flood_sig", "H_src_ip", "H_flow_bytes",
]
assert len(BASE_FEAT_NAMES) == N_BASE_PER_WIN

ALL_BASE_NAMES = [f"{p}_{n}" for p in WINDOW_PREFIXES for n in BASE_FEAT_NAMES]

# Features that get log1p transform (rates, bytes — power-law distributed)
RATE_KEYWORDS = [
    "pkt_rate", "byte_rate", "flow_rate", "avg_pkt_size",
    "byte_ratio", "H_src_ip", "H_flow_bytes",
]

# ─────────────────────────────────────────────────────────────────────────────
# Entropy helper
# ─────────────────────────────────────────────────────────────────────────────

def _shannon(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    p = counts / counts.sum()
    return float(-np.dot(p, np.log2(p + 1e-12)))


def _entropy_bucketed(vals: np.ndarray, n_buckets: int = 64) -> float:
    """Entropy of a continuous variable bucketed into n_buckets bins."""
    if vals.size == 0:
        return 0.0
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax == vmin:
        return 0.0
    b = ((vals - vmin) / (vmax - vmin) * (n_buckets - 1)).astype(np.int32)
    return _shannon(b)


# ─────────────────────────────────────────────────────────────────────────────
# Per-window base feature computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_window_features(df_win: pd.DataFrame, win_size: float) -> np.ndarray:
    """
    Compute 22-dim base feature vector for one time window.

    df_win   — DataFrame of flows inside the window (for one destination IP)
    win_size — window duration in seconds (for rate normalisation)

    Returns float32 array of shape (22,).
    Returns all-zeros if window has fewer than MIN_FLOWS flows.
    """
    feat = np.zeros(N_BASE_PER_WIN, dtype=np.float32)
    n = len(df_win)
    if n < MIN_FLOWS:
        return feat

    T = max(win_size, 1e-6)

    # ── Volume ────────────────────────────────────────────────────────────
    get = lambda col, fill=0: (
        pd.to_numeric(df_win[col], errors="coerce").fillna(fill).to_numpy(np.float64)
        if col in df_win.columns else np.full(n, fill, np.float64)
    )

    orig_bytes = get("orig_bytes")
    resp_bytes = get("resp_bytes")
    orig_pkts  = get("orig_pkts")
    resp_pkts  = get("resp_pkts")

    total_bytes = orig_bytes.sum() + resp_bytes.sum()
    total_pkts  = orig_pkts.sum()  + resp_pkts.sum()
    orig_b_sum  = orig_bytes.sum()
    resp_b_sum  = resp_bytes.sum()

    feat[0]  = total_pkts  / T                                        # pkt_rate
    feat[1]  = total_bytes / T                                        # byte_rate
    feat[2]  = n           / T                                        # flow_rate
    feat[3]  = total_bytes / total_pkts if total_pkts > 0 else 0.0   # avg_pkt_size
    feat[4]  = resp_b_sum  / (orig_b_sum + 1e-9)                     # byte_ratio

    # ── Protocol ──────────────────────────────────────────────────────────
    proto  = (df_win["proto_s"].fillna("") if "proto_s" in df_win.columns
              else pd.Series([""] * n)).str.lower()
    is_tcp = (proto == "tcp").to_numpy()
    is_udp = (proto == "udp").to_numpy()
    n_tcp  = is_tcp.sum()
    n_udp  = is_udp.sum()

    feat[5] = n_tcp / n                             # frac_tcp
    feat[6] = n_udp / n                             # frac_udp
    feat[7] = (n - n_tcp - n_udp) / n              # frac_other

    # TCP-state features (only meaningful for TCP flows)
    cstate = (df_win["conn_state"].fillna("") if "conn_state" in df_win.columns
              else pd.Series([""] * n)).str.upper()
    if n_tcp == 0:
        feat[8] = feat[9] = feat[10] = feat[11] = 0.0
    else:
        cs_tcp = cstate[is_tcp]
        n_syn  = cs_tcp.isin(SYN_STATES).sum()
        n_rst  = cs_tcp.isin(RST_STATES).sum()
        n_sf   = cs_tcp.isin(SF_STATES ).sum()
        feat[8]  = n_syn / n_tcp                          # syn_frac
        feat[9]  = n_rst / n_tcp                          # rst_frac
        feat[10] = n_sf  / n_tcp                          # sf_frac
        feat[11] = n_syn / max(n_syn + n_sf, 1)           # syn_efficiency

    dport = get("dst_port", 0).astype(np.int64)
    feat[12] = float((is_udp & (dport == 53)).sum()) / n   # dns_frac

    # ── Asymmetry / Shape ─────────────────────────────────────────────────
    feat[13] = float((resp_bytes == 0).sum()) / n                  # frac_zero_resp
    feat[14] = orig_b_sum / (total_bytes + 1e-9)                   # inbound_frac
    feat[15] = float((orig_bytes < SMALL_FLOW_THRESH).sum()) / n   # small_flow_frac

    # ── Amplification ─────────────────────────────────────────────────────
    feat[16] = float((orig_bytes > LARGE_FLOW_THRESH).sum()) / n   # large_flow_frac
    feat[17] = float((is_udp & (dport == 123)).sum()) / n          # ntp_frac

    # ── Flood signatures ──────────────────────────────────────────────────
    feat[18] = float(max(feat[5], feat[6]))                         # proto_purity
    feat[19] = feat[6] * (1.0 - feat[12] - feat[17])               # udp_flood_sig
    feat[19] = max(0.0, feat[19])

    src_hash = get("src_ip_hash", 0).astype(np.int64) % (2 ** 20)
    feat[20] = float(_shannon(src_hash))                            # H_src_ip
    feat[21] = float(_entropy_bucketed(orig_bytes))                 # H_flow_bytes

    return feat


# ─────────────────────────────────────────────────────────────────────────────
# Multi-scale feature vector for one (prefix, time-point)
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_vector(
    ts_arr:    np.ndarray,
    df_sorted: pd.DataFrame,
    t:         float,
    window_sizes: list = WINDOW_SIZES,
) -> np.ndarray:
    """
    Compute stacked multi-scale feature vector for one time point t.

    ts_arr    — sorted float array of flow timestamps
    df_sorted — DataFrame sorted by ts (same order as ts_arr)
    t         — evaluation time (flows in [t-W, t] contribute to window W)
    """
    parts = []
    for W in window_sizes:
        lo = int(np.searchsorted(ts_arr, t - W, side="left"))
        hi = int(np.searchsorted(ts_arr, t,     side="right"))
        parts.append(compute_window_features(df_sorted.iloc[lo:hi], W))
    return np.concatenate(parts).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Cross-window feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(X: np.ndarray, base_cols: list) -> tuple[np.ndarray, list]:
    """
    Append cross-window engineered features to base feature matrix X.

    X         — (N, len(base_cols)) float32 array
    base_cols — column names for X

    Returns (X_out, all_cols).
    """
    col_idx  = {c: i for i, c in enumerate(base_cols)}
    new_feat = []
    new_name = []

    def _col(name):
        idx = col_idx.get(name)
        return X[:, idx] if idx is not None else None

    # A. Rate acceleration: w2s vs w60s
    for base in ("pkt_rate", "byte_rate", "flow_rate"):
        v2  = _col(f"w2s_{base}")
        v60 = _col(f"w60s_{base}")
        if v2 is not None and v60 is not None:
            new_feat.append((v2 - v60) / (v60 + 1.0))
            new_name.append(f"accel_{base}")

    # B. Temporal std across windows (instability = DDoS ramping)
    for base in ("byte_rate", "pkt_rate", "syn_frac", "H_src_ip"):
        cols = [f"{p}_{base}" for p in WINDOW_PREFIXES]
        if all(c in col_idx for c in cols):
            stack = np.stack([X[:, col_idx[c]] for c in cols], axis=1)
            new_feat.append(stack.std(axis=1))
            new_name.append(f"tw_std_{base}")

    # C. log1p of rate and size features (power-law → more Gaussian)
    for p in WINDOW_PREFIXES:
        for base in ("byte_rate", "pkt_rate", "byte_ratio", "avg_pkt_size",
                     "H_src_ip", "H_flow_bytes"):
            v = _col(f"{p}_{base}")
            if v is not None:
                new_feat.append(np.log1p(v))
                new_name.append(f"log_{p}_{base}")

    # D. SYN efficiency × log(byte_rate) — SYN flood with real volume
    for p in WINDOW_PREFIXES:
        vs = _col(f"{p}_syn_efficiency")
        vb = _col(f"{p}_byte_rate")
        if vs is not None and vb is not None:
            new_feat.append(vs * np.log1p(vb))
            new_name.append(f"{p}_syn_x_lograte")

    # E. Amplification score: byte_ratio × dns_frac
    for p in WINDOW_PREFIXES:
        vr = _col(f"{p}_byte_ratio")
        vd = _col(f"{p}_dns_frac")
        if vr is not None and vd is not None:
            new_feat.append(vr * vd)
            new_name.append(f"{p}_amp_score")

    if new_feat:
        X_new = np.stack(new_feat, axis=1).astype(np.float32)
        X_new = np.nan_to_num(X_new, nan=0.0, posinf=0.0, neginf=0.0)
        X_out    = np.concatenate([X, X_new], axis=1)
        all_cols = base_cols + new_name
    else:
        X_out    = X
        all_cols = base_cols

    return X_out, all_cols


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation (applied identically at training and inference)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_features(X: np.ndarray, col_names: list) -> np.ndarray:
    """
    Normalize features using log1p on rate/entropy features.
    Fraction features [0,1] are left as-is (tree models don't need scaling).

    This is applied AFTER engineer_features, so 'log_*' columns are already
    log-transformed; we only transform the original rate columns that weren't
    yet touched.

    NOTE: Unlike QuantileTransformer, this is a deterministic transform with
    no fitted state — no domain shift between training and simulation.
    """
    X = X.copy()
    for i, c in enumerate(col_names):
        # Skip already-log-transformed columns
        if c.startswith("log_"):
            continue
        # Apply log1p to rate/entropy base features
        if any(kw in c for kw in RATE_KEYWORDS):
            X[:, i] = np.log1p(np.clip(X[:, i], 0.0, None))
    # Clip fraction features to [0,1] (guards against floating-point artifacts)
    frac_kw = ("frac_", "ratio", "efficiency", "inbound", "small_flow",
                "large_flow", "purity", "udp_flood_sig", "amp_score",
                "accel_", "tw_std_")
    for i, c in enumerate(col_names):
        if any(kw in c for kw in frac_kw) and not c.startswith("log_"):
            X[:, i] = np.clip(X[:, i], -10.0, 10.0)
    # Final NaN/Inf guard
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X.astype(np.float32)
