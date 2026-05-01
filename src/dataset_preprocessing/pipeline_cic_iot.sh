#!/bin/bash

# --- CONFIGURATION ---
LOGS_ROOT="logs/CIC_IoT_2023"
FAILED_DIR="data/CIC_IoT_2023/failed_pcaps"
TEMP_DIR="temp_zeek_sandbox"
TARGETS_FILE="targets.txt"

# Ensure directories exist
mkdir -p "$LOGS_ROOT"
mkdir -p "$FAILED_DIR"
mkdir -p "$TEMP_DIR"

# Absolute paths
ABS_LOGS_ROOT=$(realpath "$LOGS_ROOT")
ABS_FAILED_DIR=$(realpath "$FAILED_DIR")
ABS_TEMP_DIR=$(realpath "$TEMP_DIR")

# 1. GENERATE TARGETS LIST
cat > "$TARGETS_FILE" <<EOF
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/Benign_Final/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-ACK_Fragmentation/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-HTTP_Flood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-ICMP_Flood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-ICMP_Fragmentation/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-PSHACK_Flood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-RSTFINFlood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-SYN_Flood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-SlowLoris/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-SynonymousIP_Flood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-TCP_Flood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-UDP_Flood/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/DDoS-UDP_Fragmentation/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/Recon-PortScan/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/Recon-OSScan/
http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/PCAP/MITM-ArpSpoofing/
EOF

echo "--- STARTING PIPELINE (Visual Mode) ---"

# 2. ITERATE THROUGH FOLDERS
for url in $(cat "$TARGETS_FILE"); do
    folder_name=$(basename "$url")
    dest_folder="$ABS_LOGS_ROOT/$folder_name"
    mkdir -p "$dest_folder"

    # --- NAME SWAPPER LOGIC ---
    file_prefix="$folder_name"
    if [ "$folder_name" == "Benign_Final" ]; then
        file_prefix="BenignTraffic"
    fi

    # 3. ITERATE FILES (0 to 20)
    for i in {0..20}; do
        
        # Determine filename
        if [ "$i" -eq 0 ]; then
            filename="${file_prefix}.pcap"
        else
            filename="${file_prefix}${i}.pcap"
        fi
        
        # --- SMART SKIP CHECK ---
        expected_log="$dest_folder/${folder_name}-${i}.log"
        if [ -s "$expected_log" ]; then
            # Silent skip for speed
            continue
        fi
        
        echo ""
        echo "=========================================================="
        echo "Downloading & Processing: $filename"
        echo "=========================================================="
        
        # A. DOWNLOAD (Now Visible!)
        # Removed "> /dev/null" so you can see the bar
        # Added "--console-log-level=error" to hide junk, show bar
        aria2c -x 16 -s 4 -k 1M --user-agent="Mozilla/5.0" --console-log-level=error -d "$ABS_TEMP_DIR" -o "$filename" "${url}${filename}"
        
        if [ ! -f "$ABS_TEMP_DIR/$filename" ]; then
            echo "  -> Not Found (Skipping)"
            continue
        fi

        # B. PROCESS
        echo "  -> Analyzing with Zeek..."
        cd "$ABS_TEMP_DIR" || exit 1
        rm -f *.log
        
        zeek -C -r "$filename"
        ZEEK_EXIT=$?
        
        # C. VERIFY & ACTION
        if [ $ZEEK_EXIT -eq 0 ] && [ -s conn.log ]; then
            mv conn.log "$expected_log"
            echo "  -> SUCCESS (Log Saved)"
            rm "$filename" 
        else
            echo "  -> FAILED (Moved to Quarantine)" 
            mv "$filename" "$ABS_FAILED_DIR/${filename}"
        fi
        
        # Cleanup logs
        rm -f *.log
        cd - > /dev/null
        
        # Polite pause
        sleep 2 
    done
done

# Cleanup
rm -rf "$TEMP_DIR"
rm "$TARGETS_FILE"

echo ""
echo "[✓] PIPELINE COMPLETE."