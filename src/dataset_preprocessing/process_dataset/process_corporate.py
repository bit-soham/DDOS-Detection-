import pandas as pd
import os
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
# Change this to where your VPN/Web logs are
INPUT_ROOT = "logs/corporate_logs" 
OUTPUT_CSV = "data/processed_csvs/Corporate_VPN_benign.csv"

# Standard Zeek Headers
ZEEK_COLS = [
    "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p",
    "proto", "service", "duration", "orig_bytes", "resp_bytes",
    "conn_state", "local_orig", "local_resp", "missed_bytes",
    "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes",
    "tunnel_parents"
]

def process_corporate():
    if os.path.exists(OUTPUT_CSV): os.remove(OUTPUT_CSV)
    
    # Find all logs recursively (in case there are subfolders)
    log_files = sorted(glob.glob(f"{INPUT_ROOT}/**/*.log", recursive=True) + 
                       glob.glob(f"{INPUT_ROOT}/**/*.log.gz", recursive=True))
    
    print(f"Found {len(log_files)} logs. Processing...")

    for log_file in tqdm(log_files):
        try:
            df = pd.read_csv(log_file, sep='\t', names=ZEEK_COLS, comment='#', compression='infer')
            
            if df.empty: continue

            # Clean Numeric Columns
            numeric_cols = ['duration', 'orig_bytes', 'resp_bytes', 'missed_bytes', 
                            'orig_pkts', 'orig_ip_bytes', 'resp_pkts', 'resp_ip_bytes']
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

            # --- LABELS ---
            df['label'] = 0  # Corporate traffic is assumed Benign
            df['detailed_label'] = "Corporate_VPN_Background"
            df['dataset_source'] = "Corporate_VPN"

            # Save
            if not os.path.exists(OUTPUT_CSV):
                df.to_csv(OUTPUT_CSV, index=False)
            else:
                df.to_csv(OUTPUT_CSV, mode='a', header=False, index=False)

        except Exception as e:
            print(f"Error: {e}")

    print(f"Done. Saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    process_corporate()