#!/usr/bin/env python3
"""
zeek_to_flows_parquet_fixed.py

Safer Zeek conn logs -> Parquet converter with a fixed canonical Arrow schema.
Use if you hit "Table schema does not match schema used to create file" errors.

Usage:
  python src/zeek_to_flows_parquet_fixed.py \
    --input C:/Users/Soham/Desktop/DDOS/data/zeek_conn_logs \
    --out C:/Users/Soham/Desktop/DDOS/data/flows_parquet_unsbw \
    --dataset_tag UNSW_NB15 \
    --chunksize 200000 \
    --group-by single
"""
import argparse
import gzip
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import mmh3
import sys

# ------------------------------------------------------------------
# Canonical schema definition: change or extend if you need more fields
# ------------------------------------------------------------------
CANONICAL_FIELDS = [
    ("ts", pa.float64()),
    ("uid", pa.string()),
    ("id.orig_h", pa.string()),
    ("id.orig_p", pa.int64()),
    ("id.resp_h", pa.string()),
    ("id.resp_p", pa.int64()),
    ("proto", pa.string()),
    ("service", pa.string()),
    ("duration", pa.float64()),
    ("orig_bytes", pa.int64()),
    ("resp_bytes", pa.int64()),
    ("conn_state", pa.string()),
    ("local_orig", pa.string()),
    ("local_resp", pa.string()),
    ("missed_bytes", pa.int64()),
    ("history", pa.string()),
    ("orig_pkts", pa.int64()),
    ("orig_ip_bytes", pa.int64()),
    ("resp_pkts", pa.int64()),
    ("resp_ip_bytes", pa.int64()),
    ("tunnel_parents", pa.string()),         # explicitly string (avoid null-only inference)
    ("ip_proto", pa.string()),
    ("ts_datetime", pa.timestamp("ns")),
    ("src_ip_hash", pa.int64()),
    ("dst_ip_hash", pa.int64()),
    ("src_port", pa.int64()),
    ("dst_port", pa.int64()),
    ("proto_s", pa.string()),
    ("source_file", pa.string()),
    ("dataset_source", pa.string()),
]

CANONICAL_SCHEMA = pa.schema([pa.field(n, t) for n, t in CANONICAL_FIELDS])

# common numeric columns to coerce
NUMERIC_COLS_COERCE = {
    "ts": "float64",
    "id.orig_p": "Int64",
    "id.resp_p": "Int64",
    "duration": "float64",
    "orig_bytes": "Int64",
    "resp_bytes": "Int64",
    "missed_bytes": "Int64",
    "orig_pkts": "Int64",
    "orig_ip_bytes": "Int64",
    "resp_pkts": "Int64",
    "resp_ip_bytes": "Int64",
}

def ip_hash(ip_str, seed):
    if pd.isna(ip_str) or ip_str is None:
        return 0
    try:
        return int(mmh3.hash(str(ip_str), seed=seed, signed=False))
    except Exception:
        return 0

def detect_log_mode(path: Path):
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
    raise RuntimeError(f"No #fields header found in {path}")

def build_reader_for_log(log_path: Path, chunksize: int):
    mode = detect_log_mode(log_path)
    if mode == "json":
        try:
            return pd.read_json(str(log_path), lines=True, chunksize=chunksize)
        except TypeError:
            df = pd.read_json(str(log_path), lines=True)
            return iter([df])
    else:
        fields = read_zeek_fields(log_path)
        return pd.read_csv(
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

def coerce_chunk_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    # Start with copy to avoid mutating caller
    df = df.copy()
    # drop duplicate columns if any (Zeek sometimes repeats)
    df = df.loc[:, ~df.columns.duplicated()]

    # Ensure object dtype baseline
    df = df.astype(object)

    # Coerce numeric-ish columns
    for col, dtype in NUMERIC_COLS_COERCE.items():
        if col in df.columns:
            # use pandas numeric conversion with coerce
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = pd.NA

    # ts_datetime from ts
    if "ts" in df.columns:
        df["ts_datetime"] = pd.to_datetime(pd.to_numeric(df["ts"], errors="coerce"), unit="s", errors="coerce")
    else:
        df["ts_datetime"] = pd.NaT

    # hashed IPs
    if "id.orig_h" in df.columns:
        df["src_ip_hash"] = df["id.orig_h"].apply(lambda x: ip_hash(x, 123))
    else:
        df["src_ip_hash"] = 0
    if "id.resp_h" in df.columns:
        df["dst_ip_hash"] = df["id.resp_h"].apply(lambda x: ip_hash(x, 456))
    else:
        df["dst_ip_hash"] = 0

    # src/dst ports (as int)
    if "id.orig_p" in df.columns:
        df["src_port"] = pd.to_numeric(df["id.orig_p"], errors="coerce").fillna(0).astype(np.int64)
    else:
        df["src_port"] = np.int64(0)
    if "id.resp_p" in df.columns:
        df["dst_port"] = pd.to_numeric(df["id.resp_p"], errors="coerce").fillna(0).astype(np.int64)
    else:
        df["dst_port"] = np.int64(0)

    # Ensure tunnel_parents is always string (not null-only)
    if "tunnel_parents" in df.columns:
        df["tunnel_parents"] = df["tunnel_parents"].fillna("").astype(str)
    else:
        df["tunnel_parents"] = ""

    # provenance
    if "source_file" not in df.columns:
        df["source_file"] = ""
    if "dataset_source" not in df.columns:
        df["dataset_source"] = ""

    # proto_s fallback
    if "proto" in df.columns and "proto_s" not in df.columns:
        df["proto_s"] = df["proto"].astype(str)
    if "proto_s" not in df.columns:
        df["proto_s"] = "?"

    # Fill missing canonical columns with sensible defaults
    for name, _ in CANONICAL_FIELDS:
        if name not in df.columns:
            # set default per target Arrow type
            ftype = dict(CANONICAL_FIELDS)[name]
            if pa.types.is_integer(ftype):
                df[name] = np.int64(0)
            elif pa.types.is_floating(ftype):
                df[name] = np.float64(0.0)
            elif pa.types.is_timestamp(ftype):
                df[name] = pd.NaT
            else:
                df[name] = ""

    # Reorder columns to canonical order and coerce types compatible with Arrow
    ordered = []
    for name, atype in CANONICAL_FIELDS:
        col = df[name]
        # coerce to numpy/pandas dtypes friendly to arrow
        if pa.types.is_integer(atype):
            # convert to int64 safely (fill NaNs)
            col = pd.to_numeric(col, errors="coerce").fillna(0).astype(np.int64)
        elif pa.types.is_floating(atype):
            col = pd.to_numeric(col, errors="coerce").fillna(0.0).astype(np.float64)
        elif pa.types.is_timestamp(atype):
            col = pd.to_datetime(col, errors="coerce")
        else:  # string/other
            col = col.fillna("").astype(str)
        ordered.append(col)

    df_out = pd.concat(ordered, axis=1)
    df_out.columns = [name for name, _ in CANONICAL_FIELDS]
    return df_out

def process_group(logs, out_path: Path, dataset_tag: str, chunksize: int):
    writer = None
    parts = 0
    chunks_seen = 0
    chunks_skipped = 0
    rows_in = 0
    rows_written = 0
    write_failures = 0
    for log in tqdm(logs, desc=f"processing group ({len(logs)})"):
        try:
            reader = build_reader_for_log(log, chunksize=chunksize)
        except Exception as e:
            print(f"[warn] unable to open {log}: {e}", file=sys.stderr)
            continue

        for chunk in reader:
            if chunk is None:
                continue
            if isinstance(chunk, dict):
                chunk = pd.DataFrame([chunk])
            chunks_seen += 1
            rows_in += int(len(chunk))
            # coerce chunk to canonical DataFrame
            try:
                df_coerced = coerce_chunk_to_canonical(chunk)
            except Exception as e:
                print(f"[warn] failed coercion on chunk from {log}: {e}", file=sys.stderr)
                chunks_skipped += 1
                continue

            # ensure dataset tag present
            df_coerced["dataset_source"] = dataset_tag
            # keep per-row provenance for debugging/auditing downstream
            df_coerced["source_file"] = str(log.name)

            # create writer if not exists
            if writer is None:
                # if file exists, remove it (we will rewrite)
                if out_path.exists():
                    try:
                        out_path.unlink()
                    except Exception:
                        pass
                writer = pq.ParquetWriter(str(out_path), CANONICAL_SCHEMA, compression="snappy")

            # convert to arrow table and write
            try:
                table = pa.Table.from_pandas(df_coerced, schema=CANONICAL_SCHEMA, preserve_index=False)
                writer.write_table(table)
                parts += 1
                rows_written += int(len(df_coerced))
            except Exception as e:
                print(f"[error] write_table failed for chunk from {log}: {e}", file=sys.stderr)
                write_failures += 1
                # fallback: re-coerce from original chunk, then write with canonical schema
                try:
                    df_fallback = coerce_chunk_to_canonical(chunk)
                    df_fallback["dataset_source"] = dataset_tag
                    df_fallback["source_file"] = str(log.name)
                    table = pa.Table.from_pandas(df_fallback, schema=CANONICAL_SCHEMA, preserve_index=False)
                    writer.write_table(table)
                    parts += 1
                    rows_written += int(len(df_fallback))
                except Exception as e2:
                    print(f"[error] fallback also failed: {e2}", file=sys.stderr)
                    chunks_skipped += 1
                    continue

    if writer is not None:
        writer.close()
        print(f"[ok] wrote {out_path} ({parts} parts)")
        print(
            "[summary] "
            f"chunks_seen={chunks_seen} chunks_skipped={chunks_skipped} "
            f"write_failures={write_failures} rows_in={rows_in} rows_written={rows_written}"
        )
    else:
        print(f"[warn] nothing written for {out_path} (no valid chunks)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="root folder containing zeek conn logs (recursive)")
    ap.add_argument("--out", required=True, help="output folder for parquet files")
    ap.add_argument("--dataset_tag", default="unknown", help="dataset tag to store in dataset_source column")
    ap.add_argument("--chunksize", type=int, default=200000)
    ap.add_argument("--group-by", choices=["single", "parent"], default="single",
                    help="single => one parquet for all logs; parent => one parquet per immediate parent directory")
    args = ap.parse_args()

    input_root = Path(args.input)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    logs = sorted([p for p in input_root.rglob("*.log")] + [p for p in input_root.rglob("*.log.gz")])
    # logs = [p for p in logs if p.name.startswith("conn")]
    print(f"[info] found {len(logs)} conn log files under {input_root}")

    if args.group_by == "single":
        if len(logs) == 0:
            print("[warn] no conn logs found, exiting")
            return
        out_file = out_root / f"{args.dataset_tag}.parquet"
        # IMPORTANT: remove pre-existing file BEFORE running to avoid append/schema mismatch
        if out_file.exists():
            print(f"[info] removing existing {out_file} to ensure clean write")
            out_file.unlink()
        process_group(logs, out_file, args.dataset_tag, chunksize=args.chunksize)
    else:
        groups = {}
        for p in logs:
            parent = p.parent.name
            groups.setdefault(parent, []).append(p)
        print(f"[info] will write {len(groups)} grouped parquet files (by parent dir)")
        for gname, gfiles in groups.items():
            out_file = out_root / f"{gname}.parquet"
            if out_file.exists():
                out_file.unlink()
            print(f"[info] processing group '{gname}' ({len(gfiles)} files) -> {out_file.name}")
            process_group(sorted(gfiles), out_file, args.dataset_tag, chunksize=args.chunksize)

if __name__ == "__main__":
    main()
