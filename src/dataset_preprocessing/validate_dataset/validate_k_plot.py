#!/usr/bin/env python3
"""
validate_k_plot.py

Plots per-minute metric (flow_count or unique_src) for a single target (prefix_id, prefix_str, or sample dst IP).
Shows median, MAD-based threshold, inferred attack minutes and optional ground-truth intervals (from label_intervals.json).

Usage:
python validate_k_plot.py \
  --flows D:/data/flows_parquet \
  --target 4711 \
  --metric flow_count \
  --k 6.0 \
  --min-duration 60 \
  --label-intervals label_intervals.json \
  --prefix-registry data/prefix_registry/prefix_registry.json
"""
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mmh3
import ipaddress

try:
    import pytricia
except Exception:
    pytricia = None

def load_prefix_registry(reg_path):
    if not reg_path:
        return {}
    return json.load(open(reg_path, "rt")).get("prefix_to_id", {})

def build_trie(prefix_to_id):
    if not prefix_to_id:
        return None
    if pytricia is None:
        raise RuntimeError("pytricia required for prefix string -> id mapping")
    trie = pytricia.PyTricia(128)
    for p, pid in prefix_to_id.items():
        try:
            trie.insert(p, int(pid))
        except Exception:
            continue
    return trie

def map_ip_to_prefix(ip, trie):
    if trie is None:
        return 0
    try:
        return int(trie.get(ip) or 0)
    except Exception:
        return 0

def load_label_intervals(label_json, trie=None, prefix_to_id=None):
    if not label_json:
        return {}
    data = json.load(open(label_json, "rt"))
    out = {}
    for e in data:
        tgt = e["target"]
        start = float(e["start"])
        end = float(e["end"])
        tag = e.get("tag","")
        # try to resolve target to numeric prefix id
        if isinstance(tgt, int):
            tid = tgt
        else:
            ts = str(tgt)
            if ts.isdigit():
                tid = int(ts)
            elif "/" in ts:
                # prefix string
                if prefix_to_id and ts in prefix_to_id:
                    tid = int(prefix_to_id[ts])
                else:
                    # fallback: try to use trie to map the network address inside prefix->id
                    tid = None
            else:
                # assume single IP
                tid = map_ip_to_prefix(ts, trie) if trie is not None else 0
        if tid is None:
            continue
        out.setdefault(int(tid), []).append((start, end, tag))
    # sort intervals
    for k in out: out[k] = sorted(out[k], key=lambda x: x[0])
    return out

def aggregate_per_minute(flows_root, target_spec, prefix_to_id, trie, metric):
    """
    target_spec can be:
      - int -> numeric prefix id
      - prefix string -> find id via registry
      - ip string -> map ip -> prefix id using trie and then extract minutes for that prefix
      - None -> aggregate global (not recommended)
    """
    flows_root = Path(flows_root)
    # determine target_id if a string is given
    target_id = None
    if isinstance(target_spec, int):
        target_id = int(target_spec)
    elif isinstance(target_spec, str):
        s = target_spec.strip()
        if s.isdigit():
            target_id = int(s)
        elif "/" in s:
            # prefix string -> map via prefix_to_id
            if prefix_to_id and s in prefix_to_id:
                target_id = int(prefix_to_id[s])
            else:
                # no mapping -> cannot continue
                raise RuntimeError(f"Prefix string {s} not found in prefix registry")
        else:
            # single IP -> map to prefix id using trie
            if trie is None:
                raise RuntimeError("No trie available to map IP to prefix")
            target_id = map_ip_to_prefix(s, trie)
    else:
        raise RuntimeError("Invalid target_spec")

    # aggregate per-minute metric across parquet files for that target
    # we'll build a dict minute_ts -> metric value
    minute_counts = {}
    parquet_files = sorted(list(flows_root.rglob("*.parquet")))
    for pf in parquet_files:
        df = pd.read_parquet(pf)
        if df.shape[0] == 0 or "ts" not in df.columns:
            continue
        df = df.dropna(subset=["ts"])
        df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
        # ensure target id present or compute
        if "dst_prefix_id" in df.columns:
            df["target_id"] = df["dst_prefix_id"].fillna(0).astype(int)
        else:
            if "id.resp_h" not in df.columns:
                continue
            uniq_ips = pd.unique(df["id.resp_h"].astype(str).fillna(""))
            ip2pid = {ip: map_ip_to_prefix(ip, trie) for ip in uniq_ips}
            df["target_id"] = df["id.resp_h"].astype(str).map(ip2pid).fillna(0).astype(int)
        # filter for the target
        df = df[df["target_id"] == target_id]
        if df.shape[0] == 0:
            continue
        df["minute_ts"] = (df["ts"] // 60).astype(int) * 60
        if metric == "flow_count":
            grp = df.groupby("minute_ts").size().reset_index(name="cnt")
            for _, r in grp.iterrows():
                minute_counts[int(r["minute_ts"])] = minute_counts.get(int(r["minute_ts"]), 0) + int(r["cnt"])
        else:
            # unique_src
            if "src_ip_hash" not in df.columns and "id.orig_h" in df.columns:
                df["src_ip_hash"] = df["id.orig_h"].astype(str).apply(lambda x: mmh3.hash(str(x), seed=1234, signed=False) % (2**32))
            for (minute, group) in df.groupby("minute_ts"):
                key = int(minute)
                minute_counts.setdefault(key, set()).update(group["src_ip_hash"].astype(int).unique().tolist())
    # finalize unique_src vs flow_count
    if metric == "unique_src":
        # convert sets to counts
        final = {m: len(s) for m,s in minute_counts.items()}
    else:
        final = minute_counts
    # convert to sorted timeseries
    if not final:
        raise RuntimeError(f"No data found for target_id {target_id}")
    minutes = sorted(final.keys())
    values = np.array([final[m] for m in minutes], dtype=float)
    return minutes, values, target_id

def detect_attack_minutes(minutes, values, k, min_duration_sec):
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if mad == 0:
        mad = 1.0
    threshold = med + k * mad
    flagged = [minutes[i] for i,v in enumerate(values) if v > threshold]
    # merge contiguous flagged minutes into intervals
    if not flagged:
        return [], threshold, med, mad
    flagged = sorted(flagged)
    merged = []
    cur_start = flagged[0]
    cur_end = flagged[0] + 60
    for a in flagged[1:]:
        if a <= cur_end + 60:
            cur_end = a + 60
        else:
            if (cur_end - cur_start) >= min_duration_sec:
                merged.append((cur_start, cur_end))
            cur_start = a
            cur_end = a + 60
    if (cur_end - cur_start) >= min_duration_sec:
        merged.append((cur_start, cur_end))
    return merged, threshold, med, mad

def plot_series(minutes, values, threshold, med, inferred_intervals, ground_truth_intervals=None, target_id=None, metric_name="flow_count"):
    ts = np.array(minutes)
    plt.figure(figsize=(12,4))
    # convert minutes to seconds for plotting
    x = np.array(minutes)
    plt.plot(x, values, label=metric_name)
    plt.axhline(med, color="gray", linestyle="--", label="median")
    plt.axhline(threshold, color="red", linestyle="--", label="threshold")
    # shade inferred intervals
    for (s,e) in inferred_intervals:
        plt.axvspan(s, e, color="red", alpha=0.2)
    # overlay ground truth if present
    if ground_truth_intervals:
        for (s,e,tag) in ground_truth_intervals:
            plt.axvspan(s, e, color="green", alpha=0.2)
    plt.title(f"Target {target_id} per-minute {metric_name}")
    plt.xlabel("epoch seconds")
    plt.ylabel(metric_name)
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--flows", required=True)
    p.add_argument("--target", required=True, help="prefix_id (int) or prefix string or sample IP")
    p.add_argument("--metric", choices=["flow_count","unique_src"], default="flow_count")
    p.add_argument("--k", type=float, default=6.0)
    p.add_argument("--min-duration", type=int, default=60)
    p.add_argument("--label-intervals", default=None)
    p.add_argument("--prefix-registry", default=None)
    args = p.parse_args()

    prefix_to_id = load_prefix_registry(args.prefix_registry) if args.prefix_registry else {}
    trie = build_trie(prefix_to_id) if prefix_to_id else None
    # load label intervals for overlay (optional)
    gt_map = load_label_intervals(args.label_intervals, trie=trie, prefix_to_id=prefix_to_id) if args.label_intervals else {}
    minutes, values, target_id = aggregate_per_minute(args.flows, args.target, prefix_to_id, trie, args.metric)
    inferred_intervals, threshold, med, mad = detect_attack_minutes(minutes, values, args.k, args.min_duration)
    gt_intervals = gt_map.get(int(target_id), []) if gt_map else None
    print("median:", med, "mad:", mad, "threshold:", threshold)
    print("inferred intervals:", inferred_intervals)
    plot_series(minutes, values, threshold, med, inferred_intervals, ground_truth_intervals=gt_intervals, target_id=target_id, metric_name=args.metric)

if __name__ == "__main__":
    main()
