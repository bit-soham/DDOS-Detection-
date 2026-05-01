import csv
import pickle
import pytricia
from pathlib import Path

# Config
INPUT_CSV = Path("out/prefix_scores.csv")
OUTPUT_PKL = Path("out/prefix_trie.pkl")

def main():
    if not INPUT_CSV.exists():
        print(f"[!] Error: Could not find {INPUT_CSV}")
        return

    print(f"[*] Reading from {INPUT_CSV}...")
    
    # Initialize Tries
    trie4 = pytricia.PyTricia(32)
    trie6 = pytricia.PyTricia(128)
    
    count = 0
    
    with open(INPUT_CSV, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None) # Skip header
        
        for row in reader:
            if not row: continue
            
            prefix = row[0]
            try:
                score = float(row[1])
            except:
                continue

            # Insert into appropriate trie
            try:
                if ":" in prefix:
                    trie6[prefix] = score
                else:
                    trie4[prefix] = score
                count += 1
            except Exception as e:
                pass

    print(f"[*] Loaded {count} prefixes.")

    # --- FIXED SECTION ---
    print("[*] Freezing tries...")
    
    # Logic: If it has data, freeze it. If it's empty, set it to None.
    # This prevents the "must be frozen" error on empty tries.
    if len(trie4) > 0:
        trie4.freeze()
    else:
        trie4 = None

    if len(trie6) > 0:
        trie6.freeze()
    else:
        trie6 = None

    print(f"[*] Saving to {OUTPUT_PKL}...")
    with open(OUTPUT_PKL, "wb") as f:
        pickle.dump({"ipv4": trie4, "ipv6": trie6}, f)

    print("[✓] Success! Tries saved.")

if __name__ == "__main__":
    main()