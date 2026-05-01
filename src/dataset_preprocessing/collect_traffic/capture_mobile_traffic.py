import time
import os
import subprocess

# CONFIG
INTERFACE = "eth0"  # CHANGE THIS to your USB Tethering interface (e.g., eth1, usb0)
OUTPUT_FILE = "../data/mobile_benign.pcap"
DURATION_SEC = 60 * 5  # 5 Minutes capture

def capture_mobile_traffic():
    print("--- MOBILE TRAFFIC GENERATOR ---")
    print(f"1. Connect Phone via USB Tethering.")
    print(f"2. Ensure Laptop Wi-Fi is OFF (Use phone data).")
    print(f"3. Identification: We will capture interface '{INTERFACE}'")
    
    input("Press Enter when ready to start capturing...")
    
    print(f"[*] Starting tcpdump for {DURATION_SEC} seconds...")
    # Start tcpdump in background
    cmd = ["sudo", "tcpdump", "-i", INTERFACE, "-w", OUTPUT_FILE]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    try:
        print("\n--- ACTION REQUIRED ---")
        print("Please perform these actions on your LAPTOP (which is using mobile data):")
        print("1. [Streaming] Watch a 4K YouTube video (Burst behavior)")
        print("2. [Social] Scroll through Twitter/Reddit (Small frequent packets)")
        print("3. [Idle] Let it sit for 30 seconds (Keep-alive heartbeats)")
        print("4. [Download] Download a 10MB file")
        
        # Countdown
        for remaining in range(DURATION_SEC, 0, -1):
            print(f"Time Remaining: {remaining}s", end="\r")
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nStopping early...")
    finally:
        # Stop tcpdump cleanly
        subprocess.run(["sudo", "pkill", "tcpdump"])
        print(f"\n[✓] Saved mobile traffic to {OUTPUT_FILE}")
        print("NEXT STEP: Run 'zeek -r mobile_benign.pcap' to parse this.")

if __name__ == "__main__":
    capture_mobile_traffic()