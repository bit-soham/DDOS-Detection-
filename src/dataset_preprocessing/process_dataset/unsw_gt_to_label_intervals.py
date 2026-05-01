#!/usr/bin/env python3
"""
unsw_gt_to_label_intervals.py

Convert UNSW-NB15 (or similar) ground-truth CSV to a label_intervals.json
suitable for use with unified_build_sequences.py.

Usage examples:
  python unsw_gt_to_label_intervals.py --input UNSW-NB15_GT.csv --out label_intervals.json
  python unsw_gt_to_label_intervals.py --input UNSW-NB15_GT.csv --out label_intervals.json \
        --target-by dst_prefix --prefix-registry data/prefix_registry.json --merge-gap 1

Outputs: JSON list of entries:
  {
    "target": "149.171.126.16"  OR numeric prefix_id,
    "start": 1421927414.0,
    "end": 1421927416.0,
    "tag": "Exploits",
    "meta": {"src_ip": "...", "src_port": ..., "dst_port": ..., "proto": "..."}
  }
"""
import argparse
import json
from pathlib import Path
import pandas as pd
import ipaddress
from tqdm import tqdm
import math

# optional pytricia for prefix lookups
try:
    import pytricia
except Exception:
    pytricia = None

# ----- helpers -----
def find_column(cols, candidates):
    """
    case-insensitive fuzzy matching: returns the first column name from cols that matches any candidate (lower stripped)
    """
    lowmap = {c.lower().strip(): c for c in cols}
    for cand in candidates:
        key = cand.lower().strip()
        if key in lowmap:
            return lowmap[key]
    # try partial matching
    for cand in candidates:
        key = cand.lower().strip()
        for c in cols:
            if key in c.lower():
                return c
    return None


def load_prefix_registry(path: Path):
    j = json.load(open(path, "rt"))
    prefix_to_id = j.get("prefix_to_id", {})
    # build pytricia trie if possible
    trie = None
    if pytricia is not None:
        trie = pytricia.PyTricia(128)
        for p, pid in prefix_to_id.items():
            try:
                trie.insert(p, int(pid))
            except Exception:
                continue
    return prefix_to_id, trie

def map_ip_to_prefix_id(trie, ip_str):
    if trie is None:
        return None
    try:
        return trie.get(ip_str)  # may be None
    except Exception:
        return None

def merge_intervals_sorted(intervals, merge_gap=0.0):
    """
    intervals: list of (start,end,tag,meta_list(optional))
    merge per tag handled by caller. This merges overlapping or gap<=merge_gap intervals ignoring meta.
    Return merged list of (start,end,tag)
    """
    if not intervals:
        return []
    merged = []
    cur_s, cur_e, tag = intervals[0][0], intervals[0][1], intervals[0][2]
    for s,e,t in intervals[1:]:
        if s <= cur_e + merge_gap:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e, tag))
            cur_s, cur_e, tag = s, e, t
    merged.append((cur_s, cur_e, tag))
    return merged

# ----- main -----
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="path to ground-truth CSV (UNSW-NB15_GT.csv)")
    p.add_argument("--out", required=True, help="output json path (label_intervals.json)")
    p.add_argument("--chunksize", type=int, default=200_000)
    p.add_argument("--target-by", choices=["dst_ip","dst_prefix","src_ip"], default="dst_ip",
                   help="target mapping used by unified builder. dst_prefix requires --prefix-registry")
    p.add_argument("--prefix-registry", default=None, help="optional prefix_registry.json to map IP->prefix_id")
    p.add_argument("--label-type", choices=["binary","category","subcategory"], default="category",
                   help="what to put into 'tag' field. binary -> 'attack'; category/subcategory -> use csv column")
    p.add_argument("--merge-gap", type=float, default=0.0,
                   help="merge intervals that are within this many seconds (per target+tag)")
    p.add_argument("--min-duration", type=float, default=0.0,
                   help="ignore intervals shorter than this (seconds)")
    p.add_argument("--only_classes", nargs="*", default=None,
                   help="optional list of categories to keep (others skipped). Example: --only_classes DoS Reconnaissance")
    args = p.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.out)
    if args.prefix_registry and args.target_by == "dst_prefix" and pytricia is None:
        print("[warn] --target-by dst_prefix requested but pytricia not available; install pytricia to enable LPM mapping.")
    trie = None
    prefix_to_id = {}
    if args.prefix_registry:
        prefix_to_id, trie = load_prefix_registry(Path(args.prefix_registry))
        print(f"[info] loaded prefix registry with {len(prefix_to_id)} prefixes")

    # open CSV in chunks, detect columns
    reader = pd.read_csv(input_path, chunksize=args.chunksize, dtype=str, low_memory=False)
    first_chunk = None
    entries_by_group = {}  # key = (target, tag) -> list of (start,end,tag)
    total_rows = 0
    seen_targets = set()

    # Determine likely column names from first chunk header (we'll peek)
    # We'll iterate chunks: for first chunk, detect columns.
    for chunk in reader:
        first_chunk = chunk
        break
    if first_chunk is None:
        raise SystemExit("no data in CSV")

    cols = list(first_chunk.columns)
    # candidate names
    start_col = find_column(cols, ["Start time", "StartTime", "start_time", "start"])
    end_col = find_column(cols, ["Last time", "LastTime", "end_time", "last_time", "end"])
    src_ip_col = find_column(cols, ["Source IP", "Src IP", "src_ip", "source_ip", "SourceIP"])
    src_port_col = find_column(cols, ["Source Port","src_port","source_port"])
    dst_ip_col = find_column(cols, ["Destination IP", "Dst IP", "dst_ip", "destination_ip", "DestinationIP"])
    dst_port_col = find_column(cols, ["Destination Port","dst_port","destination_port"])
    proto_col = find_column(cols, ["Protocol","protocol","Proto"])
    category_col = find_column(cols, ["Attack category","Attack Category","Category","attack_category","attack category"])
    subcat_col = find_column(cols, ["Attack subcategory","Attack Subcategory","Attack subcategory","subcategory","Attack Name"])

    # simple sanity
    if start_col is None or end_col is None:
        raise SystemExit(f"Could not find start/end columns in CSV. Found columns: {cols}")

    # helper to process a dataframe chunk
    def process_df(df):
        nonlocal total_rows, entries_by_group, seen_targets
        total_rows += len(df)
        # iterate rows (vectorizing full complex mapping is possible but easier to keep clear)
        for _, row in df.iterrows():
            try:
                s = float(row[start_col])
                e = float(row[end_col])
            except Exception:
                continue
            if math.isnan(s) or math.isnan(e):
                continue
            if e < s:
                # swap if needed
                s,e = e,s
            if (e - s) < args.min_duration:
                continue

            # pick tag
            if args.label_type == "binary":
                tag = "attack"
            elif args.label_type == "category":
                tag = (str(row[category_col]).strip() if category_col and pd.notna(row.get(category_col)) else "unknown")
            else:
                tag = (str(row[subcat_col]).strip() if subcat_col and pd.notna(row.get(subcat_col)) else "unknown")

            if args.only_classes and tag not in args.only_classes:
                continue

            src_ip = str(row[src_ip_col]).strip() if src_ip_col and pd.notna(row.get(src_ip_col)) else None
            dst_ip = str(row[dst_ip_col]).strip() if dst_ip_col and pd.notna(row.get(dst_ip_col)) else None
            try:
                src_port = int(row[src_port_col]) if src_port_col and pd.notna(row.get(src_port_col)) else None
            except Exception:
                src_port = None
            try:
                dst_port = int(row[dst_port_col]) if dst_port_col and pd.notna(row.get(dst_port_col)) else None
            except Exception:
                dst_port = None
            proto = str(row[proto_col]).strip() if proto_col and pd.notna(row.get(proto_col)) else None

            # determine target
            if args.target_by == "dst_ip":
                target = dst_ip if dst_ip is not None else ""
            elif args.target_by == "src_ip":
                target = src_ip if src_ip is not None else ""
            elif args.target_by == "dst_prefix":
                # try to map dst_ip -> prefix_id using trie
                if dst_ip is None:
                    target = 0
                else:
                    pid = None
                    if trie is not None:
                        pid = map_ip_to_prefix_id(trie, dst_ip)
                    # if pid None but prefix_registry available as direct prefix map for exact IP strings (unlikely), fallback
                    if pid is None:
                        # fallback: 0
                        target = 0
                    else:
                        target = int(pid)
            else:
                target = dst_ip

            # we'll use meta for reference (unified loader ignores extra fields)
            meta = {"src_ip": src_ip, "dst_ip": dst_ip, "src_port": src_port, "dst_port": dst_port, "proto": proto}

            # append to group keyed by (target, tag)
            key = (str(target), tag)
            entries_by_group.setdefault(key, []).append((s, e))
            seen_targets.add(str(target))

    # process first chunk then remaining
    process_df(first_chunk)
    # continue reading remaining chunks
    for chunk in reader:
        process_df(chunk)

    # Merge intervals per (target,tag)
    out_entries = []
    print(f"[info] aggregated raw intervals: {sum(len(v) for v in entries_by_group.values())}, unique targets: {len(seen_targets)}")
    for (target, tag), intervals in tqdm(entries_by_group.items(), desc="merging intervals"):
        # sort intervals by start
        iv_sorted = sorted([(float(s), float(e), tag) for (s,e) in intervals], key=lambda x: x[0])
        merged = merge_intervals_sorted(iv_sorted, merge_gap=args.merge_gap)
        for s,e,t in merged:
            entry = {
                "target": int(target) if (str(target).isdigit()) else target,
                "start": float(s),
                "end": float(e),
                "tag": t,
                "meta": {}  # we could attach representative meta but we didn't store per-interval metas
            }
            out_entries.append(entry)

    # final write
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wt") as fh:
        json.dump(out_entries, fh, indent=2)
    print(f"[done] wrote {len(out_entries)} intervals to {out_path} (from {total_rows} rows)")

if __name__ == "__main__":
    main() 