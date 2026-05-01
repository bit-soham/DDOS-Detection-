import pandas as pd
import pickle
import time
import os
import random
import numpy as np
import warnings
from collections import deque, defaultdict

warnings.filterwarnings("ignore")

# --- CONFIG ---
STUDENT_MODEL = "models/student_model_netflow.pkl"
ATTACK_LOGS = ["logs/kenjiro_safe.log", "logs/kenjiro_attack.log"]
BENIGN_LOGS = ["logs/benign_echo.log", "logs/benign_safe.log"]

# SETTINGS
SIM_SPEED = 0.5         
WINDOW_HISTORY = 10     # Keep last 10 windows to build a solid baseline
Z_SCORE_THRESHOLD = 3   # Trigger if traffic is 3x standard deviations above normal
MIN_BASELINE_BYTES = 500 # Don't trigger on tiny random noise

# INTERNAL NETWORK MAP
VICTIM_IP = "192.168.1.100"  # The target
NORMAL_IP = "192.168.1.5"    # The control

def get_valid_path(file_list):
    for f in file_list:
        if os.path.exists(f): return f
    return None

class TrafficGenerator:
    """Simulates a router sending batches of grouped NetFlow data."""
    def __init__(self):
        att_path = get_valid_path(ATTACK_LOGS)
        ben_path = get_valid_path(BENIGN_LOGS)
        self.attack_pool = self._load(att_path, 1)
        self.benign_pool = self._load(ben_path, 0)
        self.step = 0

    def _load(self, path, label):
        if not path: return pd.DataFrame()
        try:
            cols = []
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith("#fields"):
                        cols = line.strip().split("\t")[1:]
                        break
            df = pd.read_csv(path, sep='\t', comment='#', names=cols)
            for c in ['orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts', 'duration']:
                if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
            if 'proto' in df.columns:
                df['proto'] = df['proto'].map({'tcp': 6, 'udp': 17, 'icmp': 1}).fillna(0)
            return df
        except: return pd.DataFrame()

    def get_batch(self):
        self.step += 1
        batch = []
        
        # 1. Background Noise (Always present)
        if not self.benign_pool.empty:
            batch.append(self.benign_pool.sample(n=random.randint(5, 10), replace=True).assign(**{'id.resp_h': NORMAL_IP}))
            batch.append(self.benign_pool.sample(n=random.randint(5, 10), replace=True).assign(**{'id.resp_h': VICTIM_IP}))

        # 2. THE ATTACK (Starts at step 15)
        # We simulate a "Distributed" attack by sending MANY flows (50-100) at once.
        is_attack = (self.step % 30) >= 15
        
        if is_attack and not self.attack_pool.empty:
            # Massive spike of flows targeting VICTIM_IP
            attack_traffic = self.attack_pool.sample(n=random.randint(50, 100), replace=True).copy()
            attack_traffic['id.resp_h'] = VICTIM_IP
            batch.append(attack_traffic)
            
        return pd.concat(batch).reset_index(drop=True) if batch else pd.DataFrame()

class AnomalyDetector:
    """
    STAGE A: The Crowd Watcher.
    Uses Z-Score to detect when traffic volume deviates from the "Normal Baseline".
    """
    def __init__(self):
        self.history = defaultdict(lambda: deque(maxlen=WINDOW_HISTORY))
        
    def check(self, ip, current_bytes):
        stats = self.history[ip]
        
        # Need history to calculate Z-Score
        if len(stats) < 3:
            stats.append(current_bytes)
            return False, 0.0, "Learning..."
        
        mean = np.mean(stats)
        std = np.std(stats)
        if std == 0: std = 1 # Avoid division by zero
        
        # THE MATH: How many standard deviations away is this?
        z_score = (current_bytes - mean) / std
        
        stats.append(current_bytes)
        
        # Logic: If bytes are high AND statistically weird (>3 sigma)
        if current_bytes > MIN_BASELINE_BYTES and z_score > Z_SCORE_THRESHOLD:
            return True, z_score, f"SPIKE ({z_score:.1f}σ)"
        
        return False, z_score, "Stable"

def stage_b_scan(model, df_ip, is_high_alert):
    """
    STAGE B: The AI Inspector.
    Uses 'Context-Aware' logic. If Stage A says "High Alert", 
    we lower the threshold to catch sneaky attacks.
    """
    if df_ip.empty: return 0
    
    # Prepare features
    req = ['duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts', 'id.resp_p', 'proto']
    feats = df_ip[[c for c in req if c in df_ip.columns]].copy().fillna(0)
    
    # Get Probability (Confidence %)
    # Output format: [[prob_benign, prob_attack], ...]
    probs = model.predict_proba(feats)[:, 1]
    
    # --- DYNAMIC THRESHOLD LOGIC ---
    if is_high_alert:
        # PARANOID MODE: The crowd is rioting. Arrest anyone looking even 30% suspicious.
        # This catches the "Distributed" flows that look mostly normal individually.
        threshold = 0.30
    else:
        # CHILL MODE: Everything is calm. Only arrest obvious criminals.
        # This prevents blocking legitimate users during normal times.
        threshold = 0.85
        
    # Count how many flows crossed the line
    malicious_count = sum(probs > threshold)
    return malicious_count, threshold

def main():
    print("--- CONTEXT-AWARE DDOS PROTECTION ---")
    
    try:
        with open(STUDENT_MODEL, "rb") as f:
            ai_model = pickle.load(f)
    except:
        print("[!] Model missing.")
        return

    gen = TrafficGenerator()
    detector = AnomalyDetector()
    
    print(f"[*] Target: {VICTIM_IP} | Control: {NORMAL_IP}")
    print("-" * 115)
    print(f"{'STEP':<5} | {'TARGET IP':<16} | {'VOL (Bytes)':<12} | {'STAGE A (Crowd)':<20} | {'AI THRESHOLD':<12} | {'STAGE B (Decision)'}")
    print("-" * 115)

    try:
        while True:
            batch = gen.get_batch()
            if batch.empty: continue
            
            # Group by Destination IP (Who is being hit?)
            for target_ip, df_ip in batch.groupby('id.resp_h'):
                total_bytes = df_ip['orig_bytes'].sum()
                
                # --- STAGE A ---
                is_alert, score, reason = detector.check(target_ip, total_bytes)
                
                # --- STAGE B ---
                # We pass 'is_alert' to the AI so it knows the context!
                blocked_count, used_thresh = stage_b_scan(ai_model, df_ip, is_alert)
                
                # VISUALIZATION
                RED = "\033[91m"
                GREEN = "\033[92m"
                RESET = "\033[0m"
                YELLOW = "\033[93m"
                
                vol_display = f"{int(total_bytes)}"
                thresh_display = f"{int(used_thresh*100)}%"
                
                if is_alert:
                    # System under stress
                    print(f"{gen.step:<5} | {target_ip:<16} | {RED}{vol_display:<12}{RESET} | {RED}{reason:<20}{RESET} | {YELLOW}{thresh_display:<12}{RESET} | {RED}BLOCKED {blocked_count} Flows{RESET}")
                else:
                    # System normal
                    msg = "Clean" if blocked_count == 0 else f"{YELLOW}Blocked {blocked_count} (False Pos?){RESET}"
                    print(f"{gen.step:<5} | {target_ip:<16} | {GREEN}{vol_display:<12}{RESET} | {GREEN}{reason:<20}{RESET} | {GREEN}{thresh_display:<12}{RESET} | {msg}")

            print("-" * 115)
            time.sleep(SIM_SPEED)

    except KeyboardInterrupt:
        print("\n[!] Stopped.")

if __name__ == "__main__":
    main()