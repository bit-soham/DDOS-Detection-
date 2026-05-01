import os
import gzip
import shutil
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURATION ---
# Path where your .log.gz files are currently stored
SOURCE_ROOT = "data/CIC_IoT_2023"

# Path where you want the raw .log files to go
DEST_ROOT = "logs/CIC_IoT_2023"

def decompress_and_rename():
    # Create destination directory if it doesn't exist
    os.makedirs(DEST_ROOT, exist_ok=True)

    # Find all .gz files recursively
    # We use pathlib to easily handle paths across OS (Windows/Linux)
    source_path = Path(SOURCE_ROOT)
    gz_files = list(source_path.rglob("*.gz"))

    print(f"Found {len(gz_files)} compressed logs. Starting extraction...")

    for gz_file in tqdm(gz_files, desc="Extracting"):
        try:
            # 1. Determine the Output Filename
            # If file is "DDoS-UDP_Flood-1.log.gz", result is "DDoS-UDP_Flood-1.log"
            # .stem removes the last suffix (.gz), giving us the .log filename
            output_filename = gz_file.stem

            # Optional: If you want to keep the category folder structure in the destination
            # category_folder = gz_file.parent.name
            # target_folder = os.path.join(DEST_ROOT, category_folder)
            # os.makedirs(target_folder, exist_ok=True)
            # destination_path = os.path.join(target_folder, output_filename)

            # Simple Mode (All logs into one big folder for processing)
            destination_path = os.path.join(DEST_ROOT, output_filename)

            # 2. Decompress (Stream the data to save RAM)
            with gzip.open(gz_file, 'rb') as f_in:
                with open(destination_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)

        except Exception as e:
            print(f"Error extracting {gz_file}: {e}")

    print("------------------------------------------------")
    print("[✓] EXTRACTION COMPLETE")
    print(f"    Raw logs are located in: {DEST_ROOT}")

if __name__ == "__main__":
    decompress_and_rename()