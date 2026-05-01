#!/usr/bin/env python3
"""
zeek_conn_to_parquet_merge_conn_only.py

Convert Zeek conn.* logs -> merged Parquet(s), streaming and chunked.

Usage examples:
  # merge all conn logs under input_root into a single parquet
  python zeek_conn_to_parquet_merge_conn_only.py --input zeek_conn_logs --out data/flows_parquet --dataset_tag UNSW_NB15

  # produce one parquet per immediate parent directory
  python zeek_conn_to_parquet_merge_conn_only.py --input zeek_conn_logs --out data/flows_parquet --group-by parent

Notes:
 - Only files with basename starting with "conn" are processed (conn.log, conn_1.log, conn.log.gz, etc.)
 - Default group-by is "all" (single merged output). Other options: parent, grandparent.
 - Script streams chunks and writes them via pyarrow. It does not globally sort across files.
"""
import argparse
import gzip
from pathlib import Path
import pandas as pd
import mmh3
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import re

NUMERIC_COLS = [
    "duration",
    "orig_bytes",
    "resp_bytes",
    "missed_bytes",
    "orig_pkts",
    "orig_ip_bytes",
    "resp_pkts",
    "resp_ip_bytes",
]

CONN_REGEX = re.compile(r"^conn(\b|_).*\.log(?:\.gz)?$", flags=re.IGNORECASE)

def ip_hash(ip_str, seed):
    if pd.isna(ip_str):
        return 0
    try:
        return mmh3.hash(str(ip_str), seed=seed, signed=False)
    except Exception:
        return 0

def detect_log_mode(path: Path):
    """Return 'json' or 'zeek' depending on log contents. Seeks only until first non-comment line."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith("#"):
                continue
            if ln.startswith("{") or ln.startswith("["):
                return "json"
            return "zeek"
    return "zeek"

def read_zeek_fields(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("#fields"):
                return line.strip().split("\t")[1:]
    raise RuntimeError(f"No #fields line found in {path} (maybe it's JSON-lines?)")

def iter_file_chunks(log_path: Path, chunksize: int):
    """Yield pandas DataFrame chunks for one log file, handling json and zeek ascii."""
    mode = detect_log_mode(log_path)
    if mode == "json":
        # pandas newer versions support read_json(..., lines=True, chunksize=...)
        try:
            reader = pd.read_json(str(log_path), lines=True, chunksize=chunksize)
            for chunk in reader:
                yield chunk
        except TypeError:
            # fallback: read whole file then yield single chunk
            df = pd.read_json(str(log_path), lines=True)
            yield df
    else:
        # ascii zeek with #fields header
        fields = read_zeek_fields(log_path)
        reader = pd.read_csv(
            str(log_path),
            sep="\t",
            names=fields,
            comment="#",
            compression="infer",
            dtype=str,
            chunksize=chunksize,
            na_values=["-", ""],
            low_memory=False,
        )
        for chunk in reader:
            yield chunk

def sanitize_and_enrich(chunk: pd.DataFrame, source_file: str, dataset_tag: str):
    """Perform in-place safe conversions and add derived columns."""
    # Ensure object dtype to avoid pyarrow schema surprises
    chunk = chunk.astype(object)

    # Convert numeric columns safely
    for col in NUMERIC_COLS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0)

    # ts conversions
    if "ts" in chunk.columns:
        chunk["ts"] = pd.to_numeric(chunk["ts"], errors="coerce")
        chunk["ts_datetime"] = pd.to_datetime(chunk["ts"], unit="s", errors="coerce")

    # IP hashes
    if "id.orig_h" in chunk.columns:
        chunk["src_ip_hash"] = chunk["id.orig_h"].apply(lambda x: ip_hash(x, 123))
    else:
        chunk["src_ip_hash"] = 0

    if "id.resp_h" in chunk.columns:
        chunk["dst_ip_hash"] = chunk["id.resp_h"].apply(lambda x: ip_hash(x, 456))
    else:
        chunk["dst_ip_hash"] = 0

    # Ports
    if "id.orig_p" in chunk.columns:
        chunk["src_port"] = pd.to_numeric(chunk["id.orig_p"], errors="coerce").fillna(0).astype(int)
    else:
        chunk["src_port"] = 0

    if "id.resp_p" in chunk.columns:
        chunk["dst_port"] = pd.to_numeric(chunk["id.resp_p"], errors="coerce").fillna(0).astype(int)
    else:
        chunk["dst_port"] = 0

    # protocol
    if "proto" in chunk.columns:
        chunk["proto_s"] = chunk["proto"].astype(str)
    else:
        chunk["proto_s"] = "?"

    # provenance only (no folder label)
    chunk["source_file"] = source_file
    chunk["dataset_source"] = dataset_tag

    # Remove duplicate columns (pyarrow hates them)
    chunk = chunk.loc[:, ~chunk.columns.duplicated()]

    return chunk

def group_name_for_file(log_path: Path, input_root: Path, group_by: str):
    if group_by == "all":
        # single merged group for the entire input tree
        return input_root.name or "merged"
    elif group_by == "parent":
        return log_path.parent.name or "parent"
    elif group_by == "grandparent":
        gp = log_path.parent.parent
        return gp.name if gp.name else log_path.parent.name
    else:
        return input_root.name or "merged"

def write_group_parquet(files, input_root: Path, out_root: Path, dataset_tag: str, chunksize: int, out_name: str):
    """
    Given a list of conn log files (paths), stream them and write a single parquet file
    at out_root / f"{out_name}.parquet".
    Files are processed in the sorted order of their path (natural sort).
    """
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"{out_name}.parquet"

    writer = None
    total_rows = 0

    # process files in deterministic order
    files = sorted(files, key=lambda p: str(p))
    for fpath in tqdm(files, desc=f"files->{out_name}", unit="file"):
        # stream file by chunks
        for chunk in iter_file_chunks(fpath, chunksize=chunksize):
            if chunk is None or (hasattr(chunk, "empty") and chunk.empty):
                continue
            chunk = sanitize_and_enrich(chunk, source_file=fpath.name, dataset_tag=dataset_tag)
            # create writer if first chunk
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(str(out_path), table.schema, compression="snappy")
            writer.write_table(table)
            total_rows += len(chunk)

    if writer:
        writer.close()
        print(f"[OK] wrote {total_rows} rows to {out_path}")
    else:
        print(f"[WARN] no data written for group {out_name} (no conn logs?)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="root folder containing zeek log tree (recursive)")
    ap.add_argument("--out", required=True, help="output folder to write merged parquet(s)")
    ap.add_argument("--dataset_tag", default=None, help="dataset tag to write to dataset_source column (optional)")
    ap.add_argument("--chunksize", type=int, default=200000, help="pandas chunk size")
    ap.add_argument("--group-by", choices=["all", "parent", "grandparent"], default="all",
                    help="how to group conn logs into single parquet outputs. default=all (single merged file)")
    args = ap.parse_args()

    input_root = Path(args.input).resolve()
    out_root = Path(args.out).resolve()
    dataset_tag = args.dataset_tag or input_root.name

    # find conn logs only
    all_conn_logs = [p for p in sorted(input_root.rglob("*")) if p.is_file() and CONN_REGEX.match(p.name)]
    print(f"[info] found {len(all_conn_logs)} conn log files under {input_root}")

    # group files by key (group_name)
    groups = {}
    for p in all_conn_logs:
        gname = group_name_for_file(p, input_root, args.group_by)
        groups.setdefault(gname, []).append(p)

    # write each group
    for gname, files in groups.items():
        write_group_parquet(files, input_root=input_root, out_root=out_root, dataset_tag=dataset_tag, chunksize=args.chunksize, out_name=gname)

if __name__ == "__main__":
    main()
