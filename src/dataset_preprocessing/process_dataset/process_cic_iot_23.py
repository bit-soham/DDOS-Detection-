import pandas as pd
import os
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_ROOT = "logs/CIC_IoT_2023"
OUTPUT_DIR = r"D:\\data\\processed_csvs"

# Ensure base output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Standard Zeek conn.log headers
ZEEK_COLS = [
    "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p",
    "proto", "service", "duration", "orig_bytes", "resp_bytes",
    "conn_state", "local_orig", "local_resp", "missed_bytes",
    "history", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes",
    "tunnel_parents"
]

# Columns that usually cause "Mixed Types" warnings because Zeek uses '-'
# We read them as 'object' (string) first, then convert to numbers safely.
DTYPE_OPTS = {
    'duration': object,
    'orig_bytes': object,
    'resp_bytes': object,
    'missed_bytes': object,
    'orig_pkts': object,
    'orig_ip_bytes': object,
    'resp_pkts': object,
    'resp_ip_bytes': object
}

def process_logs():
    # Get all category folders
    categories = sorted([d for d in os.listdir(INPUT_ROOT) if os.path.isdir(os.path.join(INPUT_ROOT, d))])
    
    print(f"Found {len(categories)} categories. Starting Processing...")

    # OUTER LOOP: Iterate through Categories
    for category in tqdm(categories, desc="Overall Progress", position=0):
        input_folder_path = os.path.join(INPUT_ROOT, category)
        
        # Create a specific output folder for this category
        # e.g., data/processed_csvs/DDoS-RSTFINFlood/
        category_out_dir = os.path.join(OUTPUT_DIR, category)
        os.makedirs(category_out_dir, exist_ok=True)

        # Define specific output files for this category
        attack_csv = os.path.join(category_out_dir, "attack.csv")
        benign_csv = os.path.join(category_out_dir, "benign.csv")

        # Clear existing files for this category to ensure a fresh run
        if os.path.exists(attack_csv): os.remove(attack_csv)
        if os.path.exists(benign_csv): os.remove(benign_csv)

        # --- LABELING LOGIC ---
        if "Benign" in category:
            is_attack = False
            label = 0
            detailed_label = "Benign"
        else:
            is_attack = True
            label = 1
            detailed_label = category

        # Find all .log files
        log_files = sorted(glob.glob(f"{input_folder_path}/*.log") + glob.glob(f"{input_folder_path}/*.log.gz"))

        # INNER LOOP: Iterate through Files
        for log_file in tqdm(log_files, desc=f"  -> {category}", leave=False, position=1):
            try:
                # --- CHUNKING IMPLEMENTATION ---
                # 1. chunksize=100_000 fixes MemoryError
                # 2. dtype=DTYPE_OPTS fixes DtypeWarning by forcing strings initially
                chunk_iterator = pd.read_csv(
                    log_file, 
                    sep='\t', 
                    names=ZEEK_COLS, 
                    comment='#', 
                    compression='infer', 
                    chunksize=100_000, 
                    dtype=DTYPE_OPTS  # <--- Fixes the 'Mixed Types' warning
                )

                for df_chunk in chunk_iterator:
                    if df_chunk.empty: continue

                    # --- CLEANING ---
                    # Convert the string columns we flagged earlier into numbers
                    numeric_cols = list(DTYPE_OPTS.keys())
                    for col in numeric_cols:
                        if col in df_chunk.columns:
                            # Coerce turns '-' into NaN, fillna(0) fixes it
                            df_chunk[col] = pd.to_numeric(df_chunk[col], errors='coerce').fillna(0)

                    # Add Labels
                    df_chunk['label'] = label
                    df_chunk['detailed_label'] = detailed_label
                    df_chunk['dataset_source'] = "CIC_IoT_2023"

                    # --- SPLIT & SAVE ---
                    # Even within a category folder, you might want to split logic if needed.
                    # Based on current logic, if category is Benign, everything goes to benign.csv
                    target_csv = benign_csv if "Benign" in category else attack_csv

                    if not os.path.exists(target_csv):
                        df_chunk.to_csv(target_csv, index=False)
                    else:
                        df_chunk.to_csv(target_csv, mode='a', header=False, index=False)

            except Exception as e:
                print(f"  [!] Error reading {log_file}: {e}")

    print("\nProcessing Complete.")

if __name__ == "__main__":
    process_logs()