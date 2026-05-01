#!/usr/bin/env python3
"""
01_build_windows.py  —  Streaming window feature extraction for DDoS detection.

Uses numpy cumulative sums for O(1) per-window feature queries instead of
O(n) pandas slicing — handles flood victims with 100K+ flows without stalling.

Usage:
  python src/pipeline/01_build_windows.py \\
      --cic    data/flows_parquet_cicddos/CICDDOS2019.parquet \\
      --mawi   data/flows_parquet_mawi/MAWI.parquet \\
      --labels data/label_intervals.json \\
      --out    data/windows
"""

import argparse, json, sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pipeline.features import (
    engineer_features, normalize_features, ALL_BASE_NAMES, WINDOW_SIZES,
    _shannon, _entropy_bucketed,
)

# ── Constants ─────────────────────────────────────────────────────────────────

NEEDED_COLS = [
    "ts", "id.resp_h", "proto_s", "conn_state",
    "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts",
    "src_ip_hash", "dst_port",
]
SYN_LIST = ["S0", "S1", "SHR", "OTH"]
SF_LIST  = ["SF", "S2", "S3"]
RST_LIST = ["RSTO", "RSTR", "RSTOS0", "RSTRH"]
N_BASE   = 22   # features per window
MAX_FLOWS_PER_DST = 500_000   # skip degenerate IPs (routers with millions of flows)

# ── Label index ───────────────────────────────────────────────────────────────

TAG_TO_INT = {
    "benign":0,"SYN":6,"UDP":5,"UDP-Lag":5,"NTP":7,"DNS":8,"SNMP":9,
    "SSDP":10,"WebDDoS":11,"TFTP":12,"NetBIOS":2,"LDAP":3,"MSSQL":4,"PortMap":1,
}

def build_label_index(intervals):
    idx = defaultdict(list)
    for iv in intervals:
        idx[iv["target"]].append((iv["start"], iv["end"], iv["tag"]))
    for ip in idx:
        idx[ip].sort(key=lambda x: x[0])
    return idx

def lookup_label(idx, dst_ip, ts):
    for start, end, tag in idx.get(dst_ip, []):
        if start > ts: break
        if ts <= end:  return TAG_TO_INT.get(tag, 1), tag
    return 0, "benign"

# ── O(n) groupby ──────────────────────────────────────────────────────────────

def groupby_dict(df, col):
    """Pure-Python O(n) groupby — no pandas sort, no intermediate arrays."""
    pos = {}
    arr = df[col].to_numpy(dtype=object)
    for i, v in enumerate(arr):
        k = str(v)
        if k not in pos:
            pos[k] = []
        pos[k].append(i)
    return {k: df.iloc[idxs] for k, idxs in pos.items()}

# ── Fast vectorised feature extractor ────────────────────────────────────────

def process_dst_fast(dst_ip, df_dst, label_idx, stride, is_benign):
    """
    Compute multi-scale feature vectors for one destination IP.

    Uses numpy cumulative sums: each window query is O(1) after O(n) setup.
    Handles destinations with 100K+ flows in milliseconds.
    """
    if len(df_dst) < 3:
        return []
    if len(df_dst) > MAX_FLOWS_PER_DST:
        # Skip router/gateway IPs that collect every flow — not real victims
        return []

    df = df_dst.sort_values("ts").reset_index(drop=True)
    ts = df["ts"].to_numpy(np.float64)
    t_min, t_max = ts[0], ts[-1]
    if t_max - t_min < 2.0:
        return []

    # ── Pre-compute all signal arrays once ──────────────────────────────
    def _get(col, fill=0.0):
        if col not in df.columns:
            return np.full(len(df), fill, np.float64)
        return pd.to_numeric(df[col], errors="coerce").fillna(fill).to_numpy(np.float64)

    orig_b = _get("orig_bytes")
    resp_b = _get("resp_bytes")
    orig_p = _get("orig_pkts")
    resp_p = _get("resp_pkts")
    total_b = orig_b + resp_b
    total_p = orig_p + resp_p

    proto  = df["proto_s"].fillna("").str.lower().to_numpy(dtype=str) \
             if "proto_s" in df.columns else np.full(len(df), "", dtype=str)
    cstate = df["conn_state"].fillna("").str.upper().to_numpy(dtype=str) \
             if "conn_state" in df.columns else np.full(len(df), "", dtype=str)
    dport  = _get("dst_port").astype(np.int64)
    src_h  = _get("src_ip_hash").astype(np.int64) % (2 ** 20)

    is_tcp = (proto == "tcp")
    is_udp = (proto == "udp")
    is_syn = is_tcp & np.isin(cstate, SYN_LIST)
    is_sf  = is_tcp & np.isin(cstate, SF_LIST)
    is_rst = is_tcp & np.isin(cstate, RST_LIST)
    is_dns  = is_udp & (dport == 53)
    is_ntp  = is_udp & (dport == 123)
    is_zero = (resp_b == 0)
    is_sml  = (orig_b < 100)
    is_lrg  = (orig_b > 10_000)

    # ── Cumulative sums — window sum = cs[hi] - cs[lo], O(1) ────────────
    def _cs(arr):
        return np.concatenate([[0.0], np.cumsum(arr.astype(np.float64))])

    cs_tp = _cs(total_p);  cs_tb = _cs(total_b)
    cs_ob = _cs(orig_b);   cs_rb = _cs(resp_b)
    cs_n  = _cs(np.ones(len(df)))
    cs_tcp = _cs(is_tcp);  cs_udp = _cs(is_udp)
    cs_syn = _cs(is_syn);  cs_sf  = _cs(is_sf); cs_rst = _cs(is_rst)
    cs_dns = _cs(is_dns);  cs_ntp = _cs(is_ntp)
    cs_zro = _cs(is_zero); cs_sml = _cs(is_sml); cs_lrg = _cs(is_lrg)

    def _ws(cs, lo, hi):   # window sum
        return cs[hi] - cs[lo]

    # ── Evaluation time points ───────────────────────────────────────────
    rows = []
    t_start = t_min + max(WINDOW_SIZES)
    eval_ts = np.arange(t_start, t_max, stride)

    for t in eval_ts:
        if is_benign:
            lbl, tag = 0, "benign"
        else:
            lbl, tag = lookup_label(label_idx, dst_ip, t)

        vec_parts = []
        any_nonzero = False

        for W in WINDOW_SIZES:
            lo = int(np.searchsorted(ts, t - W, "left"))
            hi = int(np.searchsorted(ts, t,     "right"))
            n  = _ws(cs_n, lo, hi)
            if n < 3:
                vec_parts.append(np.zeros(N_BASE, np.float32))
                continue

            any_nonzero = True
            sum_tp = _ws(cs_tp, lo, hi)
            sum_tb = _ws(cs_tb, lo, hi)
            sum_ob = _ws(cs_ob, lo, hi)
            sum_rb = _ws(cs_rb, lo, hi)
            n_tcp  = _ws(cs_tcp, lo, hi)
            n_udp  = _ws(cs_udp, lo, hi)
            n_syn  = _ws(cs_syn, lo, hi)
            n_sf   = _ws(cs_sf,  lo, hi)
            n_rst  = _ws(cs_rst, lo, hi)
            n_dns  = _ws(cs_dns, lo, hi)
            n_ntp  = _ws(cs_ntp, lo, hi)
            n_zero = _ws(cs_zro, lo, hi)
            n_sml  = _ws(cs_sml, lo, hi)
            n_lrg  = _ws(cs_lrg, lo, hi)

            feat = np.zeros(N_BASE, np.float32)
            feat[0]  = sum_tp / W
            feat[1]  = sum_tb / W
            feat[2]  = n      / W
            feat[3]  = sum_tb / sum_tp if sum_tp > 0 else 0
            feat[4]  = sum_rb / (sum_ob + 1e-9)
            feat[5]  = n_tcp  / n
            feat[6]  = n_udp  / n
            feat[7]  = (n - n_tcp - n_udp) / n
            feat[8]  = n_syn  / n_tcp if n_tcp > 0 else 0
            feat[9]  = n_rst  / n_tcp if n_tcp > 0 else 0
            feat[10] = n_sf   / n_tcp if n_tcp > 0 else 0
            feat[11] = n_syn  / max(n_syn + n_sf, 1)
            feat[12] = n_dns  / n
            feat[13] = n_zero / n
            feat[14] = sum_ob / (sum_tb + 1e-9)
            feat[15] = n_sml  / n
            feat[16] = n_lrg  / n
            feat[17] = n_ntp  / n
            feat[18] = max(feat[5], feat[6])
            feat[19] = max(0.0, float(feat[6] * (1.0 - feat[12] - feat[17])))

            # Entropy — O(window_size) but unavoidable; sample if huge
            sl_src = src_h[lo:hi]
            sl_ob  = orig_b[lo:hi]
            if len(sl_src) > 5000:   # subsample for speed
                rng = np.random.default_rng(int(t) % 2**31)
                idx = rng.choice(len(sl_src), 5000, replace=False)
                sl_src = sl_src[idx]
                sl_ob  = sl_ob[idx]
            feat[20] = float(_shannon(sl_src))
            feat[21] = float(_entropy_bucketed(sl_ob))

            vec_parts.append(feat)

        if not any_nonzero:
            continue

        vec = np.concatenate(vec_parts).astype(np.float32)
        rows.append({"dst_ip": dst_ip, "t": t, "label": lbl, "tag": tag, "vec": vec})

    return rows

# ── Shard writer ──────────────────────────────────────────────────────────────

def flush_rows(rows, out_dir, shard_id, feat_cols):
    if not rows:
        return shard_id, feat_cols
    vecs     = np.stack([r["vec"] for r in rows]).astype(np.float32)
    vecs_eng, eng_cols = engineer_features(vecs, ALL_BASE_NAMES)
    vecs_norm = normalize_features(vecs_eng, eng_cols)
    meta_df  = pd.DataFrame([
        {"dst_ip": r["dst_ip"], "t": r["t"], "label": r["label"], "tag": r["tag"]}
        for r in rows
    ])
    feat_df = pd.DataFrame(vecs_norm, columns=eng_cols)
    df = pd.concat([meta_df.reset_index(drop=True), feat_df], axis=1)
    path = out_dir / f"windows-{shard_id:05d}.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression="snappy")
    return shard_id + 1, eng_cols

PER_DST_FLUSH  = 15_000   # flush individual destination when it hits this many rows
TOTAL_BUF_MAX  = 80_000   # also flush ALL destinations if total buffer exceeds this

# ── CIC streaming ─────────────────────────────────────────────────────────────

def process_cic(cic_path, label_idx, out_dir, stride, rows_per_shard):
    pf = pq.ParquetFile(cic_path)
    n_rg = pf.metadata.num_row_groups
    print(f"[cic] {n_rg} row-groups, {pf.metadata.num_rows:,} flows")

    buf        = defaultdict(list)   # dst_ip -> list of DataFrames
    buf_sizes  = defaultdict(int)    # dst_ip -> accumulated row count
    total_buf  = 0
    all_rows   = []
    feat_cols  = []
    shard_id   = 0
    total = attack = 0

    def _flush_dst(dst_ip):
        nonlocal total_buf
        parts = buf.pop(dst_ip)
        total_buf -= buf_sizes.pop(dst_ip)
        df_dst = pd.concat(parts, ignore_index=True)
        return process_dst_fast(dst_ip, df_dst, label_idx, stride, False)

    def _flush_all():
        nonlocal total_buf
        keys = list(buf.keys())
        rows = []
        if keys:
            for ip in tqdm(keys, desc="[cic] flushing dsts", leave=False):
                rows.extend(_flush_dst(ip))
        total_buf = 0
        return rows

    def _write_ready(rows):
        nonlocal shard_id, total, attack, all_rows
        all_rows.extend(rows)
        while len(all_rows) >= rows_per_shard:
            shard_id, feat_cols2 = flush_rows(
                all_rows[:rows_per_shard], out_dir, shard_id, feat_cols)
            print(f"[mawi] wrote shard {shard_id-1:05d} ({rows_per_shard:,} rows)")
            print(f"[cic] wrote shard {shard_id-1:05d} ({rows_per_shard:,} rows)")
            if feat_cols2:
                feat_cols.clear(); feat_cols.extend(feat_cols2)
            s = pd.read_parquet(
                out_dir / f"windows-{shard_id-1:05d}.parquet", columns=["label"])
            attack += int((s["label"] > 0).sum())
            total  += len(s)
            all_rows[:] = all_rows[rows_per_shard:]

    for rg_i in tqdm(range(n_rg), desc="[cic]"):
        rg = pf.read_row_group(rg_i, columns=NEEDED_COLS).to_pandas()
        rg = rg.dropna(subset=["ts", "id.resp_h"])
        grps = groupby_dict(rg, "id.resp_h")

        for dst_ip, grp in grps.items():
            n = len(grp)
            buf[dst_ip].append(grp)
            buf_sizes[dst_ip] += n
            total_buf          += n

            # Per-destination flush — prevents huge single-IP accumulation
            if buf_sizes[dst_ip] >= PER_DST_FLUSH:
                _write_ready(_flush_dst(dst_ip))

        # Global flush if total buffer is large
        if total_buf >= TOTAL_BUF_MAX:
            _write_ready(_flush_all())

    # Drain remainder
    _write_ready(_flush_all())
    while all_rows:
        shard_id, feat_cols2 = flush_rows(
            all_rows[:rows_per_shard], out_dir, shard_id, feat_cols)
        if feat_cols2:
            feat_cols.clear(); feat_cols.extend(feat_cols2)
        s = pd.read_parquet(
            out_dir / f"windows-{shard_id-1:05d}.parquet", columns=["label"])
        attack += int((s["label"] > 0).sum())
        total  += len(s)
        all_rows[:] = all_rows[rows_per_shard:]

    return total, attack, shard_id, feat_cols

# ── MAWI streaming ────────────────────────────────────────────────────────────

def process_mawi(mawi_path, out_dir, stride, mawi_frac, rows_per_shard,
                 start_shard, feat_cols):
    pf   = pq.ParquetFile(mawi_path)
    n_rg = pf.metadata.num_row_groups
    rng  = np.random.default_rng(42)
    ids  = rng.choice(n_rg, size=max(1, int(n_rg * mawi_frac)),
                      replace=False).tolist()
    print(f"[mawi] {n_rg} row-groups → sampling {len(ids)} ({mawi_frac*100:.0f}%)")

    buf       = defaultdict(list)
    buf_sizes = defaultdict(int)
    total_buf = 0
    all_rows  = []
    shard_id  = start_shard
    total     = 0

    def _flush_dst_m(dst_ip):
        nonlocal total_buf
        parts = buf.pop(dst_ip)
        total_buf -= buf_sizes.pop(dst_ip)
        df_dst = pd.concat(parts, ignore_index=True)
        return process_dst_fast(dst_ip, df_dst, None, stride, True)

    for rg_i in tqdm(ids, desc="[mawi]"):
        rg = pf.read_row_group(rg_i, columns=NEEDED_COLS).to_pandas()
        rg = rg.dropna(subset=["ts", "id.resp_h"])
        grps = groupby_dict(rg, "id.resp_h")

        for dst_ip, grp in grps.items():
            n = len(grp)
            buf[dst_ip].append(grp)
            buf_sizes[dst_ip] += n
            total_buf          += n
            if buf_sizes[dst_ip] >= PER_DST_FLUSH:
                all_rows.extend(_flush_dst_m(dst_ip))

        if total_buf >= TOTAL_BUF_MAX:
            keys = list(buf.keys())
            if keys:
                for ip in tqdm(keys, desc="[mawi] flushing dsts", leave=False):
                    all_rows.extend(_flush_dst_m(ip))
            total_buf = 0

        while len(all_rows) >= rows_per_shard:
            shard_id, feat_cols2 = flush_rows(
                all_rows[:rows_per_shard], out_dir, shard_id, feat_cols)
            print(f"[mawi] wrote shard {shard_id-1:05d} ({rows_per_shard:,} rows)")
            print(f"[cic] wrote shard {shard_id-1:05d} ({rows_per_shard:,} rows)")
            if feat_cols2:
                feat_cols.clear(); feat_cols.extend(feat_cols2)
            total   += rows_per_shard
            all_rows[:] = all_rows[rows_per_shard:]

    keys = list(buf.keys())
    if keys:
        for ip in tqdm(keys, desc="[mawi] flushing dsts", leave=False):
            all_rows.extend(_flush_dst_m(ip))
    while all_rows:
        shard_id, feat_cols2 = flush_rows(
            all_rows[:rows_per_shard], out_dir, shard_id, feat_cols)
        if feat_cols2:
            feat_cols.clear(); feat_cols.extend(feat_cols2)
        total   += min(rows_per_shard, len(all_rows))
        all_rows[:] = all_rows[rows_per_shard:]

    return total, shard_id

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cic",    required=True)
    ap.add_argument("--mawi",   required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out",    default="data/windows")
    ap.add_argument("--stride", type=float, default=2.0)
    ap.add_argument("--mawi-frac",       type=float, default=0.10)
    ap.add_argument("--rows-per-shard",  type=int,   default=50_000)
    ap.add_argument("--skip-mawi",       action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.labels) as f:
        intervals = json.load(f)
    label_idx = build_label_index(intervals)
    print(f"[labels] {len(intervals):,} intervals, {len(label_idx)} target IPs")

    print("\n" + "="*60 + "\n  Phase 1/2: CIC DDoS2019\n" + "="*60)
    cic_total, cic_attack, next_shard, feat_cols = process_cic(
        Path(args.cic), label_idx, out_dir,
        stride=args.stride, rows_per_shard=args.rows_per_shard)
    pct = cic_attack / max(cic_total, 1) * 100
    print(f"\n[cic] {cic_total:,} windows  attack={cic_attack:,} ({pct:.1f}%)")

    if not args.skip_mawi:
        print("\n" + "="*60 + "\n  Phase 2/2: MAWI benign\n" + "="*60)
        mawi_total, next_shard = process_mawi(
            Path(args.mawi), out_dir,
            stride=args.stride, mawi_frac=args.mawi_frac,
            rows_per_shard=args.rows_per_shard,
            start_shard=next_shard, feat_cols=feat_cols)
        print(f"\n[mawi] {mawi_total:,} benign windows")

    # Summary
    shards = sorted(out_dir.glob("windows-*.parquet"))
    print(f"\n{'='*60}")
    print(f"  COMPLETE: {len(shards)} shards → {out_dir}")
    if feat_cols:
        print(f"  Features per row: {len(feat_cols)}")

    with open(out_dir / "meta.json", "w") as f:
        json.dump({"feature_cols": feat_cols, "stride": args.stride,
                   "window_sizes": WINDOW_SIZES}, f, indent=2)

    if shards:
        sample = pd.concat([pd.read_parquet(s, columns=["label", "tag"])
                            for s in shards[:min(10, len(shards))]])
        print(f"\n  Tag distribution (first {min(10,len(shards))} shards):")
        for tag, cnt in sample["tag"].value_counts().items():
            print(f"    {tag:20s}: {cnt:,}")
    print("="*60)


if __name__ == "__main__":
    main()
    