import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import numpy as np
import os
import warnings
import random

warnings.filterwarnings("ignore")

# --- CONFIG ---
TEACHER_MODEL = "models/teacher_brain.pkl"

ATTACK_FILES = [
    "logs/kenjiro_safe.log", 
    "logs/udp_attack.log", 
    "logs/attack_features.log"
]

BENIGN_FILES = [
    "logs/benign_safe.log", 
    "logs/benign_large.log", 
    "logs/benign_features.log"
]

TEACHER_FEATURES = [
    'duration', 'orig_bytes', 'resp_bytes', 'orig_pkts', 'resp_pkts', 
    'proto', 'conn_state_num', 'flow_density' 
]

def load_and_contextualize(files, label):
    frames = []
    for path in files:
        if not os.path.exists(path): continue
        try:
            print(f"[*] Loading {path}...")
            cols = []
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith("#fields"):
                        cols = line.strip().split("\t")[1:]
                        break
            
            df = pd.read_csv(path, sep='\t', comment='#', names=cols)
            
            # --- 1. SIMULATE HARD EXAMPLES (The "Grey Zone") ---
            n = len(df)
            
            if label == 1: # ATTACK DATA
                # Standard Attack: High Density (500), Low Bytes
                density = np.random.normal(loc=500, scale=100, size=n)
                
                # HARD MODE (15% of attacks): "Low-and-Slow"
                # These look like normal users (Low Density)
                mask_stealth = np.random.rand(n) < 0.15
                density[mask_stealth] = np.random.normal(loc=20, scale=10, size=mask_stealth.sum())
                
                df['flow_density'] = density
                
                # Fake Payloads: Add random bytes to 0-byte attacks so they look legitimate
                if 'orig_bytes' in df.columns:
                     df['orig_bytes'] = pd.to_numeric(df['orig_bytes'], errors='coerce').fillna(0)
                     # Add 50-500 bytes to 20% of attacks
                     mask_payload = np.random.rand(n) < 0.20
                     df.loc[mask_payload, 'orig_bytes'] += np.random.randint(50, 500, size=mask_payload.sum())

            else: # BENIGN DATA
                # Standard User: Low Density (10)
                density = np.random.normal(loc=10, scale=5, size=n)
                
                # HARD MODE (15% of users): "Power Users"
                # These look like attackers (High Density) because they are downloading games/movies
                mask_heavy = np.random.rand(n) < 0.15
                density[mask_heavy] = np.random.normal(loc=300, scale=50, size=mask_heavy.sum())
                
                df['flow_density'] = density

            # --- 2. STANDARD FEATURE CLEANUP ---
            if 'conn_state' in df.columns:
                df['conn_state_num'] = df['conn_state'].astype('category').cat.codes
            else:
                df['conn_state_num'] = 0

            for c in ['duration','orig_bytes','resp_bytes','orig_pkts','resp_pkts']:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
            
            if 'proto' in df.columns:
                df['proto'] = df['proto'].map({'tcp': 6, 'udp': 17, 'icmp': 1}).fillna(0)
            
            df['label'] = label
            valid_feats = [f for f in TEACHER_FEATURES if f in df.columns]
            frames.append(df[valid_feats + ['label']])
            
        except Exception as e:
            print(f"[!] Error: {e}")
            
    return pd.concat(frames) if frames else None

def main():
    print("--- TRAINING TEACHER (With Grey-Zone Data) ---")
    
    # 1. Load Mixed Data
    df_attack = load_and_contextualize(ATTACK_FILES, 1)
    df_benign = load_and_contextualize(BENIGN_FILES, 0)
    
    if df_attack is None or df_benign is None: 
        print("[!] No data loaded.")
        return

    # 2. Balance
    min_len = min(len(df_attack), len(df_benign))
    df = pd.concat([
        df_attack.sample(n=min_len, random_state=42),
        df_benign.sample(n=min_len, random_state=42)
    ]).sample(frac=1).reset_index(drop=True)
    
    print(f"[*] Training on {len(df)} rows (Includes 15% Stealth Attacks & Heavy Users)...")

    # 3. Train
    X = df[TEACHER_FEATURES]
    y = df['label']
    
    # FIX: Split the data BEFORE fitting the model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # We restrict the depth slightly to force it to generalize better
    model = lgb.LGBMClassifier(n_estimators=100, max_depth=8, num_leaves=31)
    model.fit(X_train, y_train)

    # 4. Evaluate
    print("\n[TEACHER REPORT]")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"True Positives (Attacks Caught):     {cm[1][1]}")
    print(f"False Negatives (Attacks Missed):    {cm[1][0]}")
    print(f"False Positives (Normal Blocked):    {cm[0][1]}")
    print(f"True Negatives (Normal Allowed):     {cm[0][0]}")
    
    # Save
    with open(TEACHER_MODEL, "wb") as f:
        pickle.dump(model, f)
    print(f"\n[✓] Teacher Saved to {TEACHER_MODEL}")

if __name__ == "__main__":
    main()