import pandas as pd
import os
import glob
import warnings

warnings.filterwarnings("ignore")

# CONFIG
ROOT_DIR = r"C:\\Users\Soham\Desktop\DDOS\data\iot_23_datasets_small"
OUTPUT_DIR = r"C:\\Users\Soham\Desktop\DDOS\data"
CHUNK_SIZE = 500000 # Process 500k rows at a time (Low RAM usage)

ZEEK_COLS = [
    'ts', 'uid', 'id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p', 
    'proto', 'service', 'duration', 'orig_bytes', 'resp_bytes', 
    'conn_state', 'local_orig', 'local_resp', 'missed_bytes', 
    'history', 'orig_pkts', 'orig_ip_bytes', 'resp_pkts', 'resp_ip_bytes', 
    'tunnel_parents', 'label', 'detailed_label'
]

def parse_and_write_stream(path, att_file, ben_file):
    # --- NEW PRINT STATEMENT ---
    # This prints the folder name (e.g., "CTU-Honeypot-Capture-4-1")
    folder_name = os.path.basename(os.path.dirname(path))
    print(f"[*] Processing Folder: {folder_name}")
    # ---------------------------
    
    # 1. DETERMINE LABEL FROM FOLDER NAME
    is_honeypot = "Honeypot" in path
    
    try:
        reader = pd.read_csv(
            path, 
            sep='\t', 
            comment='#', 
            names=ZEEK_COLS, 
            na_values=['-', '(empty)'], 
            low_memory=False,
            chunksize=CHUNK_SIZE 
        )

        file_att_count = 0
        file_ben_count = 0

        for chunk in reader:
            # Cleanup
            cols_to_fix = ['duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts']
            chunk[cols_to_fix] = chunk[cols_to_fix].fillna(0)
            chunk['proto'] = chunk['proto'].map({'tcp': 6, 'udp': 17, 'icmp': 1}).fillna(0)
            
            # Labeling Logic
            if is_honeypot:
                chunk['label'] = 0 # Force Benign
            else:
                chunk['label'] = chunk['label'].astype(str).apply(lambda x: 0 if 'Benign' in x else 1)

            # Select & Split
            final_cols = ['duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts', 'proto', 'label']
            clean_chunk = chunk[final_cols]

            attacks = clean_chunk[clean_chunk['label'] == 1]
            benign = clean_chunk[clean_chunk['label'] == 0]
            
            if not attacks.empty:
                attacks.to_csv(att_file, mode='a', header=False, index=False)
                file_att_count += len(attacks)
                
            if not benign.empty:
                benign.to_csv(ben_file, mode='a', header=False, index=False)
                file_ben_count += len(benign)

        print(f"    -> Flushed {file_att_count} Attacks, {file_ben_count} Benign")
        return file_att_count, file_ben_count

    except Exception as e:
        print(f"[!] Skipped {path}: {e}")
        return 0, 0

def main():
    print("--- IOT-23 TRUE STREAMING PARSER ---")
    
    # 1. Setup Output Files
    att_csv = os.path.join(OUTPUT_DIR, "iot23_master_attack.csv")
    ben_csv = os.path.join(OUTPUT_DIR, "iot23_master_benign.csv")

    # Initialize files with Headers (Overwriting old ones)
    headers = ['duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts', 'proto', 'label']
    pd.DataFrame(columns=headers).to_csv(att_csv, index=False)
    pd.DataFrame(columns=headers).to_csv(ben_csv, index=False)
    
    # 2. Find Logs
    search_path = os.path.join(ROOT_DIR, "**", "conn.log.labeled")
    files = glob.glob(search_path, recursive=True)
    
    total_att = 0
    total_ben = 0

    # 3. Process Each File
    for f in files:
        a, b = parse_and_write_stream(f, att_csv, ben_csv)
        total_att += a
        total_ben += b

    print("-" * 40)
    print(f"[✓] COMPLETED.")
    print(f"Total Attack Flows: {total_att}")
    print(f"Total Benign Flows: {total_ben}")
    print(f"Saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()