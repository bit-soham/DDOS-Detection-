# # inspect_parquet.py (fixed)
# from pathlib import Path
# import pyarrow.parquet as pq
# import pyarrow as pa
# import pandas as pd

# PARQUET_FILE = Path("D:/data/flows_parquet/Benign_Final/Benign_Final-0.part0.parquet")  # change to your file

# def inspect_file(path: Path, sample_rows: int = 10):
#     pf = pq.ParquetFile(path)
#     print("Row groups:", pf.num_row_groups)
#     print("Num rows (metadata):", pf.metadata.num_rows)
#     print("Schema:\n", pf.schema)
#     print("Columns:", [c.name for c in pf.schema])

#     # 1) Safe sample: read first row group (cheap) then take head
#     try:
#         table0 = pf.read_row_group(0)
#         df0 = table0.to_pandas()
#         print(f"\nSample rows (row_group 0, up to {sample_rows}):")
#         print(df0.head(sample_rows))
#     except Exception as e:
#         print("[!] Could not read row group 0:", e)

#     # 2) Small aggregated stats without full read: iterate row groups and compute light stats
#     try:
#         total_rows = 0
#         null_counts = None
#         min_ts = None
#         max_ts = None
#         unique_src = set()
#         for rg in range(pf.num_row_groups):
#             tbl = pf.read_row_group(rg, columns=["ts","src_ip_hash"])
#             total_rows += tbl.num_rows
#             # update ts min/max
#             if "ts" in tbl.column_names:
#                 arr = tbl.column("ts").to_pandas()
#                 cur_min = arr.min()
#                 cur_max = arr.max()
#                 if min_ts is None or (cur_min is not None and cur_min < min_ts):
#                     min_ts = cur_min
#                 if max_ts is None or (cur_max is not None and cur_max > max_ts):
#                     max_ts = cur_max
#             # accumulate unique src hashes (careful with memory; for large files you can approximate)
#             if "src_ip_hash" in tbl.column_names:
#                 unique_src.update(tbl.column("src_ip_hash").to_pylist())
#             # compute null counts for this row-group (first few columns only)
#             if rg == 0:
#                 df_small = tbl.to_pandas()
#                 null_counts = df_small.isna().sum().to_dict()
#         print(f"\nAggregated (approx) rows counted via row-groups: {total_rows}")
#         print("Estimated ts min/max:", min_ts, max_ts)
#         if null_counts:
#             print("Null counts (sample row-group):")
#             for k,v in null_counts.items():
#                 print(f"  {k}: {v}")
#         print("Unique src_ip_hash (approx):", len(unique_src))
#     except Exception as e:
#         print("[!] Error while computing aggregated stats:", e)


# if __name__ == "__main__":
#     inspect_file(PARQUET_FILE, sample_rows=5)
import pyarrow.parquet as pq
pf = pq.ParquetFile("D:/data/flows_parquet/Benign_Final/Benign_Final-0.part0.parquet")
print("rows:", pf.metadata.num_rows)
tbl = pf.read_row_group(0, columns=["ts","src_ip_hash","dst_ip_hash","orig_bytes","orig_pkts","proto_s"])
df = tbl.to_pandas()
print(df.head())
print("unique src:", df["src_ip_hash"].nunique())
print("ts min/max:", df["ts"].min(), df["ts"].max())
