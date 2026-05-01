#!/usr/bin/env python3
"""
summarize_csv.py

Stream a (large) CSV file and produce:
 - column list
 - total row count
 - per-column inferred type (from sample) and null counts
 - top-k frequent values per column (streamed)
 - approximate unique counts (if not huge)
 - numeric summary (min, max, mean, std) for numeric columns (streamed)
 - example rows (first N)
 - label distribution for common label columns (label, attack_cat, class, category)

Outputs summary to stdout and writes JSON summary to <input_csv>.summary.json

Usage:
    python summarize_csv.py --files UNSW-NB15_1.csv UNSW-NB15_2.csv --chunksize 200000 --sample_rows 10 --topk 10

Notes:
 - Works in streaming mode (chunksize). Memory-friendly.
 - If a column has > max_unique_track unique values, unique_count reported as ">>max_unique_track"
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

COMMON_LABEL_COLS = ["label", "attack_cat", "attack", "class", "category", "label_tag"]

def is_ip_like(s: str) -> bool:
    if s is None:
        return False
    return bool(IP_RE.match(str(s).strip()))

def safe_to_numeric(series):
    return pd.to_numeric(series, errors="coerce")

def process_file(path: Path, chunksize=200_000, sample_rows=5, topk=10, max_unique_track=100_000):
    info = {}
    info["file"] = str(path)
    info["file_stem"] = path.stem
    info["total_rows"] = 0
    info["columns"] = []
    info["example_rows"] = []

    # streaming structures
    null_counts = Counter()
    topk_counters = defaultdict(Counter)   # col -> Counter for topk
    unique_trackers = defaultdict(set)     # col -> set (only up to max_unique_track)
    numeric_stats = {}  # col -> dict(count, sum, sumsq, min, max)
    seen_cols = None
    dtypes_sample = {}
    sample_df = None

    # First, read a small sample to infer columns & dtypes and examples
    try:
        sample_df = pd.read_csv(path, nrows=max(10000, sample_rows), low_memory=False)
        seen_cols = list(sample_df.columns)
        # save few example rows
        info["example_rows"] = sample_df.head(sample_rows).to_dict(orient="records")
        # record inferred dtypes from sample
        for c in seen_cols:
            dtypes_sample[c] = str(sample_df[c].dtype)
    except Exception as e:
        # If headerless or weird formatting, try with no header and fallback to byte scan
        raise RuntimeError(f"Failed to read sample from {path}: {e}")

    # initialize numeric_stats keys for numeric-like columns from sample
    numeric_candidates = []
    for c in seen_cols:
        # treat as numeric candidate if sample can coerce with minimal NaNs
        coerced = pd.to_numeric(sample_df[c], errors="coerce")
        nan_ratio = coerced.isna().mean()
        if nan_ratio < 0.9:  # somewhat numeric
            numeric_candidates.append(c)
            numeric_stats[c] = {
                "count": 0,
                "sum": 0.0,
                "sumsq": 0.0,
                "min": None,
                "max": None
            }

    # chunked streaming pass to compute overall stats
    reader = pd.read_csv(path, chunksize=chunksize, low_memory=False)
    total_rows = 0
    for chunk in tqdm(reader, desc=f"Scanning {path.name}"):
        if chunk.shape[0] == 0:
            continue
        total_rows += int(len(chunk))

        # ensure columns consistent
        cols = list(chunk.columns)
        if set(cols) != set(seen_cols):
            # align columns to seen_cols ordering; missing columns -> fillna
            for c in seen_cols:
                if c not in chunk.columns:
                    chunk[c] = pd.NA
            # drop unexpected extra columns? keep them appended
            for c in chunk.columns:
                if c not in seen_cols:
                    seen_cols.append(c)
                    dtypes_sample[c] = str(chunk[c].dtype)
                    # initialize counters
                    topk_counters[c] = Counter()
                    unique_trackers[c] = set()
                    # numeric test
                    coerced = pd.to_numeric(chunk[c], errors="coerce")
                    if coerced.notna().any():
                        numeric_stats[c] = {"count": 0, "sum": 0.0, "sumsq": 0.0, "min": None, "max": None}

        # null counts
        for c in seen_cols:
            if c in chunk.columns:
                null_counts[c] += int(chunk[c].isna().sum())
            else:
                null_counts[c] += int(len(chunk))

        # topk counters and unique trackers
        for c in seen_cols:
            if c not in chunk.columns:
                continue
            # for memory safety, cast to string for counting keys
            vals = chunk[c].astype(str).fillna("")
            topk_counters[c].update(vals.tolist())
            if len(unique_trackers[c]) <= max_unique_track:
                unique_trackers[c].update(set(vals.unique().tolist()))
                # if too large, we will stop tracking exactly
                if len(unique_trackers[c]) > max_unique_track:
                    # mark with a sentinel by leaving the set as is (we'll treat as 'too many')
                    pass

        # numeric incremental stats
        for c in list(numeric_stats.keys()):
            if c not in chunk.columns:
                continue
            colnum = safe_to_numeric(chunk[c])
            # drop nans
            valid = colnum.dropna()
            if valid.size == 0:
                continue
            s = float(valid.sum())
            ssq = float((valid.astype(float) ** 2).sum())
            cnt = int(valid.count())
            mn = float(valid.min())
            mx = float(valid.max())
            st = numeric_stats[c]
            st["count"] += cnt
            st["sum"] += s
            st["sumsq"] += ssq
            st["min"] = mn if (st["min"] is None) else min(st["min"], mn)
            st["max"] = mx if (st["max"] is None) else max(st["max"], mx)

    info["total_rows"] = int(total_rows)

    # compile column summaries
    cols_summary = []
    for c in seen_cols:
        col_info = {"column": c, "sample_dtype": dtypes_sample.get(c, None)}
        col_info["null_count"] = int(null_counts.get(c, 0))
        # unique count
        ut = unique_trackers.get(c, set())
        if isinstance(ut, set):
            if len(ut) > max_unique_track:
                col_info["unique_count_estimate"] = f">{max_unique_track}"
            else:
                col_info["unique_count_estimate"] = len(ut)
                # add a few unique samples
                col_info["unique_samples"] = list(sorted(list(ut))[:min(20, len(ut))])
        else:
            col_info["unique_count_estimate"] = None

        # top-k frequent
        topk_list = topk_counters[c].most_common(topk)
        # convert '' placeholder back to NaN hint
        topk_list_clean = []
        for v, cnt in topk_list:
            vs = None if v == "nan" or v == "" else v
            topk_list_clean.append({"value": vs, "count": int(cnt)})
        col_info["topk"] = topk_list_clean

        # whether looks like an IP column (based on sample values)
        looks_ip = False
        if info["example_rows"]:
            # check example rows
            try:
                ex = info["example_rows"][0].get(c, None)
                looks_ip = is_ip_like(ex)
            except Exception:
                looks_ip = False
        col_info["looks_like_ip"] = bool(looks_ip)

        # numeric summary
        if c in numeric_stats:
            st = numeric_stats[c]
            if st["count"] > 0:
                mean = st["sum"] / st["count"]
                var = max(0.0, (st["sumsq"] / st["count"]) - (mean ** 2))
                std = math.sqrt(var)
                col_info["numeric"] = {
                    "count": int(st["count"]),
                    "min": st["min"],
                    "max": st["max"],
                    "mean": mean,
                    "std": std
                }
            else:
                col_info["numeric"] = None
        else:
            col_info["numeric"] = None

        cols_summary.append(col_info)

    info["columns"] = cols_summary

    # label distributions for common label columns
    label_stats = {}
    # re-scan topk counters for labels (we captured string versions)
    for lab_col in COMMON_LABEL_COLS:
        if lab_col in seen_cols:
            # extract topk from topk_counters
            counts = topk_counters.get(lab_col, Counter())
            # convert 'nan' or '' to actual None / 'NaN' handling
            parsed = {}
            for k, v in counts.most_common(200):
                key = None if k == "" else k
                parsed[str(key)] = int(v)
            label_stats[lab_col] = parsed
    info["label_distributions_sampled_top"] = label_stats

    # write JSON summary next to CSV
    out_json = path.with_suffix(path.suffix + ".summary.json")
    with open(out_json, "wt", encoding="utf8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # pretty print summary to stdout
    print("\n=== Summary for:", path.name, "===")
    print("Total rows:", info["total_rows"])
    print("Columns found:", len(seen_cols))
    for cinfo in cols_summary:
        col = cinfo["column"]
        print(f" - {col}: nulls={cinfo['null_count']}, uniq≈{cinfo['unique_count_estimate']}, top:{[(t['value'], t['count']) for t in cinfo['topk'][:5]]}")
        if cinfo["numeric"]:
            ns = cinfo["numeric"]
            print(f"    numeric: n={ns['count']} min={ns['min']} max={ns['max']} mean={ns['mean']:.3f} std={ns['std']:.3f}")
    if label_stats:
        print("\nLabel columns (sampled top counts):")
        for k, v in label_stats.items():
            print(" ", k, "=>", dict(list(v.items())[:10]))
    print("\nExample rows (first {}):".format(len(info["example_rows"])))
    for r in info["example_rows"]:
        print(" ", {k: v for k, v in r.items() if k in seen_cols})
    print("\nJSON summary written to:", out_json)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True, help="CSV file(s) to summarize")
    p.add_argument("--chunksize", type=int, default=200_000)
    p.add_argument("--sample_rows", type=int, default=5)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--max_unique_track", type=int, default=100_000)
    args = p.parse_args()

    for f in args.files:
        path = Path(f)
        if not path.exists():
            print("[skip] file not found:", f)
            continue
        try:
            process_file(path, chunksize=args.chunksize, sample_rows=args.sample_rows, topk=args.topk, max_unique_track=args.max_unique_track)
        except Exception as e:
            print("[error] processing", f, ":", e)


if __name__ == "__main__":
    main()
