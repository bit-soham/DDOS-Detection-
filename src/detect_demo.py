import pandas as pd
import pickle
import time
import sys
import os
import warnings# --- FIX: SILENCE WARNINGS ---
warnings.filterwarnings("ignore", category=UserWarning)

# --- CONFIG ---
MODEL_FILE = "models/ddos_model.pkl"

# We try multiple options for the files to be safe
ATTACK_OPTIONS = ["logs/kenjiro_safe.log", "logs/kenjiro_attack.log", "logs/attack_features.log"]
BENIGN_OPTIONS = ["logs/benign_safe.log", "logs/benign_echo.log", "logs/benign_features.log"]

def get_first_valid_file(file_list):
    """Finds the first file in the list that actually exists."""
    for path in file_list:
        if os.path.exists(path):
            return path
    return None

def load_zeek_data(path, label):
    if not path or not os.path.exists(path): 
        return pd.DataFrame()
    
    cols = []
    try:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.startswith("#fields"):
                    cols = line.strip().split("\t")[1:]
                    break
    except:
        return pd.DataFrame()

    if not cols: return pd.DataFrame()
    
    # Load and sample strictly 500 rows to keep simulation fast
    df = pd.read_csv(path, sep='\t', comment='#', names=cols)
    if len(df) > 500:
        df = df.sample(n=500, random_state=42)
        
    df['label'] = label
    return df

def preprocess_flow(row_data):
    drop_cols = ['ts', 'uid', 'id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p', 'proto', 'label']
    features = row_data.drop(labels=[c for c in drop_cols if c in row_data.index])
    features = pd.to_numeric(features, errors='coerce').fillna(0)
    return features.values.reshape(1, -1)

def main():
    print("--- SYSTEM BOOT ---")
    
    # 1. Locate Files
    attack_file = get_first_valid_file(ATTACK_OPTIONS)
    benign_file = get_first_valid_file(BENIGN_OPTIONS)
    
    print(f"[*] Loading Attack Source: {attack_file}")
    print(f"[*] Loading Benign Source: {benign_file}")
    
    if not attack_file or not benign_file:
        print("[!] CRITICAL ERROR: Could not find logs. Check your 'logs/' folder.")
        sys.exit(1)

    # 2. Load Data
    df_attack = load_zeek_data(attack_file, "ATTACK")
    df_benign = load_zeek_data(benign_file, "BENIGN")
    
    print(f"[*] Loaded {len(df_attack)} attack flows and {len(df_benign)} benign flows.")

    # 3. Combine
    full_stream = pd.concat([df_attack, df_benign], ignore_index=True)
    full_stream = full_stream.sample(frac=1).reset_index(drop=True)

    # 4. Load Model
    try:
        with open(MODEL_FILE, "rb") as f:
            model = pickle.load(f)
    except:
        print("[!] Model not found.")
        sys.exit(1)

    # 5. Start Simulation
    print(f"\n[*] Starting Real-Time Detection Simulation...")
    print("-" * 65)
    print(f"{'TYPE':<10} | {'PREDICTION':<15} | {'STATUS'}")
    print("-" * 65)

    try:
        for index, row in full_stream.iterrows():
            input_features = preprocess_flow(row)
            prediction = model.predict(input_features)[0]
            
            truth = row['label']
            result = "DDoS ATTACK" if prediction == 1 else "Benign"
            
            RED = "\033[91m"
            GREEN = "\033[92m"
            RESET = "\033[0m"
            
            if prediction == 1:
                status = f"{RED}[!!! ALERT !!!]{RESET}"
            else:
                status = f"{GREEN}[SAFE]{RESET}"

            print(f"{truth:<10} | {result:<15} | {status}")
            time.sleep(0.05) 

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped.")

if __name__ == "__main__":
    main()