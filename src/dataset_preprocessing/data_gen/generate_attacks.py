import sys
import time
import random
import os
from scapy.all import *

# CONFIG
OUTPUT_DIR = "data/synthetic_pcap"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# TARGET CONFIG
TARGET_IP = "192.168.1.100"  # The victim
BATCH_SIZE = 10000           # Write to disk every 10k packets to save RAM

# --- UTILS ---
def random_public_ip():
    """Generates a random public IP to simulate a global botnet."""
    # Avoid private ranges (10.x, 192.168.x) to look like real internet traffic
    d1 = random.randint(11, 191) 
    d2 = random.randint(1, 255)
    d3 = random.randint(1, 255)
    d4 = random.randint(1, 255)
    return f"{d1}.{d2}.{d3}.{d4}"

def random_subnet_ip(subnet_prefix="192.168.1"):
    return f"{subnet_prefix}.{random.randint(1, 254)}"

# --- 1. APPLICATION LAYER (L7) ---

def generate_slowloris(filename="slowloris_huge.pcap", count=2000000):
    print(f"[*] Generating Slowloris ({count} flows) from distributed IPs...")
    pkts = []
    
    for i in range(count):
        # SIMULATION: Each flow comes from a different infected bot
        src = random_public_ip() 
        sport = random.randint(1024, 65535)
        
        # 1. SYN
        ip = IP(src=src, dst=TARGET_IP)
        syn = TCP(sport=sport, dport=80, flags="S", seq=1000)
        
        # 2. ACK (Handshake complete)
        ack = TCP(sport=sport, dport=80, flags="A", seq=1001, ack=1)
        
        # 3. ATTACK: Partial Header
        payload = f"X-Keep-Alive: {random.randint(1, 5000)}\r\n"
        push = TCP(sport=sport, dport=80, flags="PA", seq=1001, ack=1)
        
        pkts.extend([ip/syn, ip/ack, ip/push/payload])
        
        # Write Batch
        if len(pkts) >= BATCH_SIZE * 3:
            wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
            pkts = [] # Clear RAM
            if i % 50000 == 0: print(f"    -> Progress: {i}/{count}")
            
    if pkts: wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
    print(f"[✓] Finished {filename}")

def generate_http_flood(filename="http_flood_huge.pcap", count=500000):
    print(f"[*] Generating HTTP Flood ({count} flows)...")
    pkts = []
    user_agents = ["Mozilla/5.0", "Chrome/90.0", "Bot/1.0", "Safari/537.36"]
    
    for i in range(count):
        src = random_public_ip()
        sport = random.randint(1024, 65535)
        
        payload = f"GET /login HTTP/1.1\r\nHost: {TARGET_IP}\r\nUser-Agent: {random.choice(user_agents)}\r\n\r\n"
        pkt = IP(src=src, dst=TARGET_IP) / TCP(sport=sport, dport=80, flags="PA") / payload
        pkts.append(pkt)
        
        if len(pkts) >= BATCH_SIZE:
            wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
            pkts = []
            if i % 50000 == 0: print(f"    -> Progress: {i}/{count}")
            
    if pkts: wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
    print(f"[✓] Finished {filename}")

# --- 2. EVASION & STEALTH ---

def generate_pulse_wave(filename="pulse_wave_huge.pcap", total_pkts=500000):
    """
    Simulates a coordinated Pulse Wave.
    500,000 packets delivered in high-intensity bursts.
    """
    print(f"[*] Generating Pulse Wave ({total_pkts} packets)...")
    pkts = []
    
    # We will generate bursts until we hit the total count
    generated_so_far = 0
    
    while generated_so_far < total_pkts:
        # BURST PHASE: Generate 1000 packets rapidly
        for _ in range(1000):
            if generated_so_far >= total_pkts: break
            
            # Massive distribution: Random IPs hitting target
            pkt = IP(src=random_public_ip(), dst=TARGET_IP) / UDP(dport=80) / Raw(load="X"*100)
            pkts.append(pkt)
            generated_so_far += 1
        
        # Write Batch
        if len(pkts) >= BATCH_SIZE:
            wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
            pkts = []
            if generated_so_far % 50000 == 0: print(f"    -> Progress: {generated_so_far}/{total_pkts}")

    if pkts: wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
    print(f"[✓] Finished {filename}")

def generate_carpet_bombing(filename="carpet_bombing_huge.pcap", count=500000):
    print(f"[*] Generating Carpet Bombing ({count} flows)...")
    pkts = []
    
    for i in range(count):
        src = random_public_ip()
        # DESTINATION: Random IP inside the target subnet (The evasion technique)
        dst = random_subnet_ip("192.168.1") 
        
        pkt = IP(src=src, dst=dst) / UDP(dport=443) / Raw(load="A"*50)
        pkts.append(pkt)
        
        if len(pkts) >= BATCH_SIZE:
            wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
            pkts = []
            if i % 50000 == 0: print(f"    -> Progress: {i}/{count}")
            
    if pkts: wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
    print(f"[✓] Finished {filename}")

if __name__ == "__main__":
    # Clean up old files to ensure fresh start
    if os.path.exists(OUTPUT_DIR):
        print("Cleaning old synthetic files...")
        for f in os.listdir(OUTPUT_DIR):
            os.remove(os.path.join(OUTPUT_DIR, f))
    
    print("--- ULTRA-SCALE ATTACK GENERATOR STARTING ---")
    print("Note: Generating 2 Million+ packets. This may take 20-40 minutes.")
    
    generate_slowloris()
    generate_http_flood()
    generate_pulse_wave()
    generate_carpet_bombing()
    
    print("--- GENERATION COMPLETE ---")