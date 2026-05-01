#!/usr/bin/env python3
# validate_label_intervals.py
import json, argparse
from pathlib import Path
from collections import defaultdict

def load_intervals(path):
    data = json.load(open(path,"rt"))
    # normalize into per-target list of (start,end,tag,source)
    per = defaultdict(list)
    for e in data:
        tid = int(e["target"])
        per[tid].append((float(e["start"]), float(e["end"]), e.get("tag",""), e.get("source","")))
    for k in per:
        per[k].sort()
    return per

def check_overlaps(per):
    conflicts = []
    for tid, ints in per.items():
        for i in range(len(ints)-1):
            s1,e1,tag1,_ = ints[i]
            s2,e2,tag2,_ = ints[i+1]
            if s2 < e1: # overlap
                conflicts.append((tid, (s1,e1,tag1),(s2,e2,tag2)))
    return conflicts

def simple_stats(per):
    stats = {}
    for tid, ints in per.items():
        total_seconds = sum(e-s for s,e,_,_ in ints)
        stats[tid] = {"num_intervals": len(ints), "total_covered_s": total_seconds}
    return stats

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--intervals", required=True)
    p.add_argument("--parquet-root", default=None, help="optional to check that targets exist in parquet (not required)")
    args = p.parse_args()

    per = load_intervals(Path(args.intervals))
    print("loaded targets:", len(per))

    conf = check_overlaps(per)
    print("overlapping-intervals count:", len(conf))
    if conf:
        print("example overlaps (first 10):")
        for c in conf[:10]:
            print(c)

    stats = simple_stats(per)
    # print small sample stats
    sample = list(stats.items())[:10]
    for tid, s in sample:
        print("tid", tid, "num_intervals", s["num_intervals"], "total_seconds", s["total_covered_s"])
    # optionally check if prefixes exist in parquet - lightweight (only filenames)
    if args.parquet_root:
        from pathlib import Path
        proot = Path(args.parquet_root)
        # collect prefix ids found in parquets if dst_prefix_id column exists by quick scan (best-effort)
        found = set()
        for fp in proot.rglob("*.parquet"):
            try:
                import pyarrow.parquet as pq
                md = pq.read_metadata(str(fp))
                # can't easily read column values without loading; skip deep check
                # This is a placeholder: if you want a full check, we can load unique dst_prefix_id values per file
            except Exception:
                pass
        print("parquet existence check: not implemented deep - run custom check if needed")
    print("done.")
