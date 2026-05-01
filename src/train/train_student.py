import pandas as pd
import pickle
import time
import os
import random
import warnings
warnings.filterwarnings("ignore")

# --- CONFIG ---
STUDENT_MODEL = "models/student_model_netflow.pkl"
# Try to find the correct logs automatically
ATTACK_LOGS = ["logs/kenjiro_safe.log", "logs/kenjiro_attack.log"]
BENIGN_LOGS = ["logs/benign_echo.log", "logs/benign_safe.log"]

# SIMULATION SETTINGS
WINDOW_SIZE = 50        # Process 50 flows per batch
THRESHOLD_BYTES = 50000 # Trigger if bandwidth > 50KB per batch
THRESHOLD_PKTS = 200    # Trigger if packets > 200 per batch (Catches SYN Floods)

def get_valid_path(file_list):
    for f in file_list:
        if os.path.exists(f): return f
    return None

class TrafficCollector:
    def __init__(self):
        att_path = get_valid_path(ATTACK_LOGS)
        ben_path = get_valid_path(BENIGN_LOGS)
        
        print(f"[*] Loading Attack Data: {att_path}")
        print(f"[*] Loading Benign Data: {ben_path}")
        
        self.attack_pool = self._load_data(att_path, 1)
        self.benign_pool = self._load_data(ben_path, 0)
        
        if self.attack_pool.empty or self.benign_pool.empty:
            print("[!] CRITICAL: Data missing. Check file paths!")
            
    def _load_data(self, path, label):
        if not path: return pd.DataFrame()
        try:
            # 1. Read Headers
            cols = []
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith("#fields"):
                        cols = line.strip().split("\t")[1:]
                        break
            
            # 2. Read Data
            df = pd.read_csv(path, sep='\t', comment='#', names=cols)
            df['label'] = label
            
            # 3. CLEAN UP DATA (Crucial Fix)
            # Replace Zeek's '-' with 0 and force numbers
            for col in ['orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts', 'duration']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

            # Convert proto
            if 'proto' in df.columns:
                df['proto'] = df['proto'].map({'tcp': 6, 'udp': 17, 'icmp': 1}).fillna(0)
                
            return df
        except Exception as e:
            print(f"[!] Error loading {path}: {e}")
            return pd.DataFrame()

    def get_window(self):
        # 30% chance of attack wave
        is_attack_wave = random.random() < 0.3
        
        if is_attack_wave:
            n_attack = random.randint(35, 50) # Mostly attack
            n_benign = WINDOW_SIZE - n_attack
        else:
            n_benign = random.randint(40, 50) # Mostly benign
            n_attack = WINDOW_SIZE - n_benign

        batch = []
        if not self.attack_pool.empty:
            batch.append(self.attack_pool.sample(n=n_attack, replace=True))
        if not self.benign_pool.empty:
            batch.append(self.benign_pool.sample(n=n_benign, replace=True))
            
        if not batch: return pd.DataFrame()
        return pd.concat(batch).sample(frac=1).reset_index(drop=True)

def stage_a_check(window_df):
    """
    Stage A: Heuristic Check
    Checks BOTH Bandwidth (Bytes) and Packet Intensity (Pkts)
    """
    total_bytes = window_df['orig_bytes'].sum()
    total_pkts = window_df['orig_pkts'].sum()
    
    # Trigger if Bytes are high OR Packets are high
    triggered = (total_bytes > THRESHOLD_BYTES) or (total_pkts > THRESHOLD_PKTS)
    
    return triggered, total_bytes, total_pkts

def stage_b_scan(model, window_df):
    """Stage B: AI Prediction"""
    req_cols = ['duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts', 'id.resp_p', 'proto']
    
    # Extract features
    features = window_df[[c for c in req_cols if c in window_df.columns]].copy()
    features = features.fillna(0)
    
    return model.predict(features)

def main():
    print("--- RUNTIME DDOS PROTECTION SYSTEM ---")
    print(f"[*] Loading AI Brain: {STUDENT_MODEL}")
    
    try:
        with open(STUDENT_MODEL, "rb") as f:
            student_model = pickle.load(f)
    except:
        print("[!] Model not found. Run train_student.py first!")
        return

    collector = TrafficCollector()
    print("\n[*] System Armed. Monitoring Traffic Stream...")
    print("-" * 85)
    print(f"{'WIN':<5} | {'VOL (Bytes)':<12} | {'PPS (Pkts)':<10} | {'STAGE A':<15} | {'STAGE B (AI)'}")
    print("-" * 85)

    window_id = 1
    try:
        while True:
            window_df = collector.get_window()
            if window_df.empty: continue

            # --- STAGE A ---
            alert, vol, pkts = stage_a_check(window_df)
            
            RED = "\033[91m"
            GREEN = "\033[92m"
            RESET = "\033[0m"
            YELLOW = "\033[93m"

            vol_str = f"{int(vol)}"
            pkt_str = f"{int(pkts)}"

            if not alert:
                # TRAFFIC NORMAL
                print(f"{window_id:<5} | {GREEN}{vol_str:<12}{RESET} | {GREEN}{pkt_str:<10}{RESET} | {GREEN}CLEAN{RESET}           | Skipped")
            else:
                # SUSPICIOUS
                # --- STAGE B ---
                preds = stage_b_scan(student_model, window_df)
                detected = sum(preds)
                
                # Logic for display
                if detected > 0:
                    status = f"{RED}BLOCKED {detected}{RESET}"
                    stage_a_status = f"{RED}TRIGGERED{RESET}"
                else:
                    status = f"{YELLOW}False Alarm{RESET}"
                    stage_a_status = f"{YELLOW}CHECKING...{RESET}"

                print(f"{window_id:<5} | {RED}{vol_str:<12}{RESET} | {RED}{pkt_str:<10}{RESET} | {stage_a_status:<24} | {status}")

            window_id += 1
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[!] System Shutdown.")

if __name__ == "__main__":
    main()