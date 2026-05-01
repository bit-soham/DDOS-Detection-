from scapy.all import *
import os

# CONFIG
OUTPUT_FILE = "data/udp_attack.pcap"

def generate_udp_flood():
    print(f"[*] Generating UDP Flood PCAP to {OUTPUT_FILE}...")
    
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)

    packets = []
    # Generate 2,000 malicious UDP packets
    for i in range(2000):
        # Spoofed IP (Attacker) -> Victim
        pkt = IP(src="10.0.0.66", dst="192.168.1.105") / \
              UDP(sport=1234, dport=80) / \
              Raw(load="X" * 1024) # 1KB of junk data per packet
        packets.append(pkt)

    # Write to file
    wrpcap(OUTPUT_FILE, packets)
    print(f"[✓] Successfully created {OUTPUT_FILE} ({len(packets)} packets)")

if __name__ == "__main__":
    generate_udp_flood()