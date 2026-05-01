
# --- PATH CONFIGURATION ---
SOURCE_ROOT="data/data/CIC_IoT_2023"
LOGS_ROOT="logs/CIC_IoT_2023"
TEMP_DIR="temp_zeek_work_area"  # <--- The Sandbox

mkdir -p "$LOGS_ROOT"
mkdir -p "$TEMP_DIR"

# Get absolute path of the logs root so we can find it from inside the temp dir
ABS_LOGS_ROOT=$(realpath "$LOGS_ROOT")

echo "--- STARTING SANDBOXED ZEEK PROCESSING ---"

for category_path in "$SOURCE_ROOT"/*; do
    if [ -d "$category_path" ]; then
        category_name=$(basename "$category_path")
        echo "Processing Category: $category_name"
        
        # Create destination folder for this category
        target_log_folder="$ABS_LOGS_ROOT/$category_name"
        mkdir -p "$target_log_folder"
        
        for pcap_file in "$category_path"/*.pcap; do
            [ -e "$pcap_file" ] || continue
            
            # Get absolute path of the PCAP (needed because we change directories)
            abs_pcap_path=$(realpath "$pcap_file")
            filename=$(basename "$pcap_file" .pcap)
            expected_log="$target_log_folder/${filename}.log"
            if [ -s "$expected_log" ]; then
                # Silent skip for speed
                continue
            fi
            # --- CRITICAL SAFETY STEP ---
            # 1. Jump into the empty temporary sandbox
            cd "$TEMP_DIR" || exit 1
            
            # 2. Clear ONLY this sandbox (Safe because it's a dedicated temp folder)
            rm -f *.log

            echo -n "  -> Analyzing $filename ... "
            
            # 3. Run Zeek (Outputs will land inside TEMP_DIR)
            zeek -C -r "$abs_pcap_path"
            ZEEK_EXIT_CODE=$?

            # 4. Check & Move
            if [ $ZEEK_EXIT_CODE -eq 0 ] && [ -s conn.log ]; then
                # Move the good log out of the sandbox to the safe zone
                mv conn.log "$target_log_folder/${filename}.log"
                
                echo "SUCCESS"
                
                # 5. Jump back to project root
                cd ..
                
                # 6. Delete the PCAP (Only if success)
                # rm "$abs_pcap_path"
            else
                echo "FAILED (Exit Code: $ZEEK_EXIT_CODE)"
                cd ..
                # We do NOT delete the PCAP if it failed
            fi
        done
        
        # Try to remove the category folder (only if empty)
        rmdir "$category_path" 2>/dev/null
    fi
done

# Cleanup the sandbox folder itself
rm -rf "$TEMP_DIR"

echo "[✓] DONE. No external logs were touched."