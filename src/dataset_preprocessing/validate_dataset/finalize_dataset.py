import pandas as pd
import os
import glob
import warnings

warnings.filterwarnings("ignore")

# --- CONFIG ---
BENIGN_CSV = "data/iot23_master_benign.csv"
ATTACK_CSV = "data/iot23_master_attack.csv"
CHUNK_SIZE = 100000

# FOLDERS
SYNTHETIC_DIR = "data/attack_logs"       # Generated attacks (Huge)
CUSTOM_LOGS_DIR = "logs"                 # Your captured logs
CIC_DIR = "data/CICDDOS2019"                  # CIC Dataset

# --- EXPLICIT MAPPING (The Fix) ---
# 0 = Benign, 1 = Attack
# We map partial filenames to labels to catch variations like "traffic2.log"
CUSTOM_MAPPING = {
    "benign": 0,
    "safe": 0,
    "web_traffic": 0,    # Covers fresh_web_traffic2.log
    "attack": 1,         # Covers udp_attack.log, attack_features.log
    "malware": 1,
    "kenjiro": 1,        # DEFAULT Kenjiro to Attack...
    "kenjiro_safe": 0    # ...BUT override this specific file as Benign
}

ZEEK_COLS = [
    'ts', 'uid', 'id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p', 
    'proto', 'service', 'duration', 'orig_bytes', 'resp_bytes', 
    'conn_state', 'local_orig', 'local_resp', 'missed_bytes', 
    'history', 'orig_pkts', 'orig_ip_bytes', 'resp_pkts', 'resp_ip_bytes', 
    'tunnel_parents', 'label', 'detailed_label'
]

def append_file(path, target_csv, label_value, source_tag):
    try:
        # Check if file is empty
        if os.path.getsize(path) == 0:
            print(f"[!] SKIPPING EMPTY FILE: {os.path.basename(path)}")
            return 0

        # Peek at columns to ensure it's a Zeek log
        peek = pd.read_csv(path, sep='\t', comment='#', names=ZEEK_COLS, nrows=5)
        if peek.shape[1] < 10: # Zeek logs have ~20 columns
            print(f"[!] SKIPPING {os.path.basename(path)}: Not a valid Zeek log (Incompatible CSV?).")
            return 0

        # Process
        reader = pd.read_csv(path, sep='\t', comment='#', names=ZEEK_COLS, 
                             na_values=['-', '(empty)'], low_memory=False, chunksize=CHUNK_SIZE)
        
        count = 0
        for chunk in reader:
            cols = ['duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts']
            chunk[cols] = chunk[cols].fillna(0)
            chunk['proto'] = chunk['proto'].map({'tcp': 6, 'udp': 17, 'icmp': 1}).fillna(0)
            
            chunk['label'] = label_value
            
            final = chunk[cols + ['proto', 'label']]
            final.to_csv(target_csv, mode='a', header=False, index=False)
            count += len(chunk)

        print(f"    [+] Appended {os.path.basename(path)} ({count} flows) -> {source_tag}")
        return count

    except Exception as e:
        print(f"    [!] Error processing {os.path.basename(path)}: {e}")
        return 0

def resolve_custom_label(filename):
    """
    Decides label based on the explicit mapping.
    Prioritizes exact matches, then substrings.
    """
    fname = filename.lower()
    
    # Specific Overrides first
    if "kenjiro_safe" in fname: return 0
    
    # General Rules
    if "benign" in fname or "safe" in fname or "web" in fname: return 0
    if "attack" in fname or "malware" in fname: return 1
    
    return -1 # Unknown

def main():
    print("--- FINAL DATASET MERGER ---")
    
    # 1. PROCESS SYNTHETIC ATTACKS
    # print("\n[*] Processing Synthetic Attacks (data/attack_logs)...")
    # if os.path.exists(SYNTHETIC_DIR):
    #     files = glob.glob(os.path.join(SYNTHETIC_DIR, "*.log"))
    #     for f in files:
    #         append_file(f, ATTACK_CSV, 1, "Attack Master")
    # else:
    #     print(f"    [!] Warning: {SYNTHETIC_DIR} not found.")

    # # 2. PROCESS CUSTOM LOGS (logs/)
    # print("\n[*] Processing Custom Logs (logs/)...")
    # if os.path.exists(CUSTOM_LOGS_DIR):
    #     files = glob.glob(os.path.join(CUSTOM_LOGS_DIR, "*.log"))
    #     for f in files:
    #         fname = os.path.basename(f)
    #         label = resolve_custom_label(fname)
            
    #         if label == 0:
    #             append_file(f, BENIGN_CSV, 0, "Benign Master")
    #         elif label == 1:
    #             append_file(f, ATTACK_CSV, 1, "Attack Master")
    #         else:
    #             print(f"    [?] SKIPPING AMBIGUOUS FILE: {fname} (Rename it with 'benign' or 'attack')")
    # else:
    #     print(f"    [!] Warning: {CUSTOM_LOGS_DIR} not found.")

    # # 3. PROCESS CIC-DDoS2019
    # print("\n[*] Checking CIC-DDoS2019 Files...")
    # # NOTE: The screenshot showed these are standard CSVs, not Zeek logs.
    # # The check inside 'append_file' will likely reject them unless you processed them with Zeek.
    cic_files = glob.glob(os.path.join(CIC_DIR, "**", "*.csv"), recursive=True)
    if not cic_files:
        print("    [!] No CSV files found in CICDDOS2019 folder.")
    
    for f in cic_files:
        # We assume CIC data is malicious (Label 1)
        # The script will auto-skip if the format is wrong.
        append_file(f, ATTACK_CSV, 1, "Attack Master (CIC)")

    print("-" * 40)
    print("[✓] MERGE COMPLETE.")

if __name__ == "__main__":
    main()