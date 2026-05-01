#!/usr/bin/env python3
"""
inspect_sequences.py (fixed)

Inspect and summarize .pt sequence shards produced by build_sequences.py.

This version ensures JSON-serializability by converting tuple keys, numpy/torch types, etc.
"""
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict
import math
import numbers

import torch
import numpy as np
from tqdm import tqdm

def safe_torch_load(path: Path):
    try:
        return torch.load(str(path), map_location="cpu")
    except Exception as e:
        print(f"[warn] failed to load {path}: {e}")
        return None

def flatten_maybe_list(obj):
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("sequences", "data", "items"):
            if k in obj and isinstance(obj[k], list):
                return obj[k]
        vals = list(obj.values())
        if vals and all(isinstance(v, list) for v in vals):
            out = []
            for v in vals:
                out.extend(v)
            return out
        return [obj]
    return []

def tensor_to_py(v):
    try:
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu().numpy()
            return numpy_to_py(a)
        if isinstance(v, np.ndarray):
            return numpy_to_py(v)
    except Exception:
        pass
    return v

def numpy_to_py(a):
    # convert numpy arrays and scalars to python lists / scalars
    if isinstance(a, np.ndarray):
        # If large, convert to list may be heavy - but we only sample small pieces
        return a.tolist()
    if isinstance(a, (np.integer, np.int64, np.int32)):
        return int(a)
    if isinstance(a, (np.floating, np.float64, np.float32)):
        return float(a)
    return a

def make_json_serializable(obj):
    """
    Recursively convert obj to JSON-serializable structures:
      - dict keys -> str
      - numpy / torch scalars & arrays -> python scalars & lists
      - tuples/lists -> lists
      - other non-serializable -> str()
    """
    # Simple primitives
    if obj is None:
        return None
    if isinstance(obj, (str, bool, type(None))):
        return obj
    if isinstance(obj, numbers.Integral) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, numbers.Real):
        try:
            # handle numpy floats
            return float(obj)
        except Exception:
            return obj
    # torch / numpy
    if isinstance(obj, torch.Tensor) or isinstance(obj, np.ndarray):
        try:
            return numpy_to_py(obj.detach().cpu().numpy() if isinstance(obj, torch.Tensor) else obj)
        except Exception:
            try:
                return numpy_to_py(np.array(obj))
            except Exception:
                return str(obj)
    # dict -> convert keys to strings
    if isinstance(obj, dict):
        new = {}
        for k, v in obj.items():
            # convert key to string
            try:
                key = str(k)
            except Exception:
                key = json.dumps(make_json_serializable(k), default=str)
            new[key] = make_json_serializable(v)
        return new
    # list/tuple/set -> list
    if isinstance(obj, (list, tuple, set)):
        out = []
        for v in obj:
            out.append(make_json_serializable(v))
        return out
    # numpy scalar
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    # fallback for other objects
    try:
        return str(obj)
    except Exception:
        return repr(obj)

def summarize_shard(shard_path: Path, max_examples=3):
    obj = safe_torch_load(shard_path)
    items = flatten_maybe_list(obj)
    if not items:
        return {"file": str(shard_path), "n": 0, "error": "no items or failed to load"}

    summary = {"file": str(shard_path), "n": len(items)}
    label_counter = Counter()
    seq_len_counter = Counter()
    flows_shapes = Counter()
    ts_starts = []
    ts_ends = []
    orig_feature_stats = {"channels": []}
    example_records = []

    numeric_flow_channels = None

    for i, it in enumerate(items):
        if not isinstance(it, dict):
            continue

        # label detection
        if "label" in it:
            try:
                lab = it["label"]
                if hasattr(lab, "item"):
                    lab = lab.item()
                if isinstance(lab, (list, tuple, np.ndarray, torch.Tensor)):
                    lab_vals = tensor_to_py(lab)
                    if isinstance(lab_vals, list):
                        for lv in lab_vals:
                            label_counter.update([int(lv)])
                else:
                    label_counter.update([int(lab)])
            except Exception:
                pass
        elif "labels" in it:
            try:
                lab = it["labels"]
                lab_vals = tensor_to_py(lab)
                if isinstance(lab_vals, list):
                    for lv in lab_vals:
                        label_counter.update([int(lv)])
                else:
                    label_counter.update([int(lab_vals)])
            except Exception:
                pass

        # seq_len
        if "seq_len" in it:
            try:
                seq_len_counter.update([int(it["seq_len"])])
            except Exception:
                pass
        else:
            if "flows_matrix" in it:
                try:
                    fm = it["flows_matrix"]
                    if isinstance(fm, torch.Tensor):
                        fm_arr = fm.detach().cpu().numpy()
                    elif isinstance(fm, np.ndarray):
                        fm_arr = fm
                    else:
                        fm_arr = np.array(fm)
                    if fm_arr.ndim >= 1:
                        seq_len_counter.update([int(fm_arr.shape[0])])
                except Exception:
                    pass

        # flows_matrix stats
        if "flows_matrix" in it:
            try:
                fm = it["flows_matrix"]
                if isinstance(fm, torch.Tensor):
                    fm_arr = fm.detach().cpu().numpy()
                elif isinstance(fm, np.ndarray):
                    fm_arr = fm
                else:
                    fm_arr = np.array(fm)
                flows_shapes.update([tuple(fm_arr.shape)])
                # start/end timestamps
                if "start_ts" in it:
                    try:
                        ts_starts.append(float(it["start_ts"]))
                    except Exception:
                        pass
                if "end_ts" in it:
                    try:
                        ts_ends.append(float(it["end_ts"]))
                    except Exception:
                        pass
                # collect small sample for channel stats
                if fm_arr.ndim == 2:
                    numeric_flow_channels = fm_arr.shape[1]
                    # downsample rows to limit memory (take up to 256 rows)
                    rr = fm_arr
                    if rr.shape[0] > 256:
                        rr = rr[:256, :]
                    orig_feature_stats["channels"].append(rr)
            except Exception:
                pass

        # example records (convert tensors -> lists)
        if len(example_records) < max_examples:
            ex = {}
            for k, v in it.items():
                try:
                    if isinstance(v, torch.Tensor):
                        ex[k] = numpy_to_py(v.detach().cpu().numpy())
                    elif isinstance(v, np.ndarray):
                        ex[k] = numpy_to_py(v)
                    else:
                        ex[k] = v
                except Exception:
                    try:
                        ex[k] = str(v)
                    except Exception:
                        ex[k] = repr(type(v))
            example_records.append(make_json_serializable(ex))

    # aggregate feature channel stats
    channel_stats = {}
    if orig_feature_stats.get("channels"):
        try:
            big = np.vstack(orig_feature_stats["channels"])
            means = np.nanmean(big, axis=0).tolist()
            stds = np.nanstd(big, axis=0).tolist()
            mins = np.nanmin(big, axis=0).tolist()
            maxs = np.nanmax(big, axis=0).tolist()
            channel_stats = {"channels": int(numeric_flow_channels), "mean": means, "std": stds, "min": mins, "max": maxs}
        except Exception:
            channel_stats = {}

    ts_range = {}
    if ts_starts:
        ts_range["start_min"] = float(min(ts_starts))
        ts_range["start_max"] = float(max(ts_starts))
    if ts_ends:
        ts_range["end_min"] = float(min(ts_ends))
        ts_range["end_max"] = float(max(ts_ends))

    summary.update({
        "label_counts": dict(label_counter),
        "seq_len_counts": dict(seq_len_counter),
        "flows_shapes_counts": {str(k): int(v) for k, v in flows_shapes.items()},
        "channel_stats": channel_stats,
        "timestamp_ranges": ts_range,
        "example_records": example_records
    })
    return summary

def aggregate_all(input_dir: Path, max_files=None, max_examples=3):
    pt_files = sorted(list(input_dir.rglob("*.pt")))
    out = {"input_dir": str(input_dir), "n_files": len(pt_files), "files": []}
    if max_files:
        pt_files = pt_files[:max_files]
    for p in tqdm(pt_files, desc="files->pt"):
        s = summarize_shard(p, max_examples=max_examples)
        out["files"].append(s)

    # global aggregation
    global_label = Counter()
    global_seq_len = Counter()
    global_flow_shapes = Counter()
    channels_collected = []
    for f in out["files"]:
        if "label_counts" in f:
            for k, v in f["label_counts"].items():
                try:
                    global_label.update({int(k): int(v)})
                except Exception:
                    try:
                        global_label.update({int(float(k)): int(v)})
                    except Exception:
                        pass
        if "seq_len_counts" in f:
            for k, v in f["seq_len_counts"].items():
                try:
                    global_seq_len.update({int(k): int(v)})
                except Exception:
                    pass
        if "flows_shapes_counts" in f:
            for k, v in f["flows_shapes_counts"].items():
                global_flow_shapes.update({k: int(v)})
        if f.get("channel_stats"):
            channels_collected.append(f["channel_stats"])

    summary = {
        "n_files_processed": len(out["files"]),
        "global_label_counts": dict(global_label),
        "global_seq_len_counts": dict(global_seq_len),
        "global_flow_shapes": dict(global_flow_shapes),
        "per_file": out["files"]
    }
    if channels_collected:
        summary["representative_channel_stats"] = channels_collected[0]
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="directory with .pt shards")
    ap.add_argument("--out", default="sequences_summary.json", help="output json summary")
    ap.add_argument("--max_files", type=int, default=None, help="limit files to inspect")
    ap.add_argument("--max_examples", type=int, default=3, help="how many example records per shard to show")
    args = ap.parse_args()

    inp = Path(args.input_dir)
    if not inp.exists():
        print("input_dir not found:", inp)
        return

    summary = aggregate_all(inp, max_files=args.max_files, max_examples=args.max_examples)
    # ensure JSON-serializable
    safe_summary = make_json_serializable(summary)

    with open(args.out, "wt", encoding="utf-8") as fh:
        json.dump(safe_summary, fh, indent=2)
    print("[done] wrote", args.out)
    print("Files processed:", summary["n_files_processed"])
    print("Global label counts:", summary.get("global_label_counts", {}))
    print("Global seq_len counts:", summary.get("global_seq_len_counts", {}))
    print("Global flow shapes:", summary.get("global_flow_shapes", {}))

if __name__ == "__main__":
    main()
