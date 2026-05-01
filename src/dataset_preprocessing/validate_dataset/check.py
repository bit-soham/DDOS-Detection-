# import pandas as pd

# # Load just the first 1000 rows to check
# df = pd.read_csv("data/processed_csvs/CIC_IoT_2023_attack.csv", nrows=1000)

# print("--- Data Check ---")
# print(df[['duration', 'orig_bytes', 'resp_bytes']].head())
# print("\nAre there any dashes '-' left?")

# # Check if any column still has the object type (Strings) instead of Float/Int
# print(df.dtypes)
# inspect_parquet.py
import pandas as pd
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path

p = r"C:\Users\Soham\Desktop\DDOS\data\flows_parquet_unsbw\UNSBW_NB15.parquet"  # adjust path

print("Parquet file:", p)
# show arrow schema if available
try:
    t = pq.read_table(str(p), columns=[])
    print("Arrow schema:")
    print(t.schema)
except Exception as e:
    print("Could not read Arrow schema quickly:", e)

# load a small sample (or full file if it's small)
df = pd.read_parquet(str(p))
print("\nRows:", len(df))
print("\nColumns and dtypes:")
print(df.dtypes)

print("\nNull counts (top columns):")
print(df[["ts","ts_datetime","orig_bytes","resp_bytes","orig_pkts","resp_pkts","id.orig_h","id.resp_h"]].isna().sum())

# head & tail
print("\nFirst 5 rows:")
print(df.head().to_dict(orient="records")[:5])

# proto/service distributions
print("\nproto_s value counts (top 20):")
print(df["proto_s"].value_counts().head(20))

print("\nservice value counts (top 20):")
print(df["service"].fillna("").value_counts().head(20))

# Check ts and ts_datetime units: if ts_datetime is huge it's likely ms
print("\nExample ts values (min,max,mean):", df["ts"].min(), df["ts"].max(), df["ts"].mean())
print("Example ts_datetime sample values (head):", df["ts_datetime"].head(5).tolist())

# Detect if ts_datetime is in ms (looks > 1e12)
td_sample = df["ts_datetime"].dropna().iloc[:5] if len(df["ts_datetime"].dropna())>0 else []
if len(td_sample)>0:
    # if ts_datetime are numeric (not pandas.Timestamp), show min
    sample0 = td_sample.iloc[0]
    if isinstance(sample0,(int,float,np.integer,np.floating)):
        print("ts_datetime looks numeric -> might be epoch in ms.")
    else:
        print("ts_datetime type:", type(sample0))
# quick check for suspicious 0-byte flows
zero_bytes = (df["orig_bytes"].fillna(0).astype(int) + df["resp_bytes"].fillna(0).astype(int))==0
print(f"\nFlows with 0 total bytes: {zero_bytes.sum()} ({100*zero_bytes.mean():.2f}%)")
