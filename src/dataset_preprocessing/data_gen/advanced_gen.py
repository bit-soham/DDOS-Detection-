import time
import random
import os
import math
from scapy.all import *

# --- CONFIG ---
OUTPUT_DIR = "data/synthetic_pcap/advanced"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

TARGET_IP = "192.168.1.100"
TOTAL_PACKETS = 100000  # We generate fewer but HIGHER QUALITY packets per run
BATCH_SIZE = 2000       # Write to disk frequently to keep RAM low

# --- REALISM DATABASE ---
# Real User-Agents to confuse the AI
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.1 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:89.0) Gecko/20100101 Firefox/89.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 14_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.0 Mobile/15E148 Safari/604.1"
]

# Real TCP Window sizes (Not just random 65535)
WIN_SIZES = [64240, 65535, 8192, 29200]

class VirtualBot:
    """
    Simulates a persistent bot device. 
    It keeps the same IP, TTL, and Window Size for its entire life 
    so the AI sees 'consistent' traffic flow, not random noise.
    """
    def __init__(self):
        self.ip = f"{random.randint(11, 191)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}"
        self.ttl = random.randint(50, 128) # Linux=64, Win=128
        self.win = random.choice(WIN_SIZES)
        self.ua = random.choice(USER_AGENTS)
        self.seq = random.randint(1000, 999999) # Initial Sequence Number
        self.sport = random.randint(1024, 65535)

    def next_seq(self, increment):
        self.seq += increment
        return self.seq

# --- ADVANCED ATTACK PROFILES ---

def gen_pareto_burst(filename="advanced_pulse_wave.pcap"):
    """
    Simulates 'Pulse Wave' using Pareto Distribution.
    Hackers use this to bypass rate limits by bursting strictly 
    during specific milliseconds.
    """
    print(f"[*] Generating Advanced Pulse Wave (Fractal Timing): {filename}...")
    pkts = []
    bots = [VirtualBot() for _ in range(500)] # 500 Bots in this swarm
    
    current_time = 1000.0 # Arbitrary start time
    
    for i in range(TOTAL_PACKETS):
        bot = random.choice(bots)
        
        # FRACTAL TIMING: Real traffic is bursty.
        # We use a Pareto distribution to decide time gaps.
        # shape=1.5 is common for internet traffic self-similarity.
        inter_arrival = random.paretovariate(1.5) * 0.001 
        current_time += inter_arrival
        
        # Payload: Random high-entropy bytes (simulating Encrypted/Game traffic)
        payload_len = random.randint(50, 1200)
        payload = os.urandom(payload_len) 
        
        pkt = IP(src=bot.ip, dst=TARGET_IP, ttl=bot.ttl) / \
              UDP(sport=bot.sport, dport=443) / \
              Raw(load=payload)
              
        pkt.time = current_time # SCAPY handles the timestamp
        pkts.append(pkt)
        
        if len(pkts) >= BATCH_SIZE:
            wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
            pkts = []
            print(f"    -> Progress: {i}/{TOTAL_PACKETS}")
            
    if pkts: wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)

def gen_smart_slowloris(filename="advanced_slowloris.pcap"):
    """
    Simulates a 'Smart' Slowloris.
    It establishes a connection, then sends header fragments 
    JUST before the server timeout (e.g., every 15-20s) to stay alive stealthily.
    """
    print(f"[*] Generating Stealth Slowloris (Stateful): {filename}...")
    pkts = []
    bots = [VirtualBot() for _ in range(200)] # Smaller swarm, more stealthy
    
    # We simulate a timeline of 1 hour
    timeline = 0.0
    
    for i in range(TOTAL_PACKETS):
        bot = random.choice(bots)
        
        # 1. ESTABLISHMENT (SYN -> SYN-ACK -> ACK)
        # We simulate that the connection is ALREADY open to save packet space
        # and focus on the attack behavior (the Keep-Alive headers)
        
        # Randomize "Keep-Alive" timing (stealthy hackers drift their timing)
        wait_time = random.uniform(5.0, 15.0) 
        timeline += 0.05 # Global time ticks forward slightly
        
        # Construct a sophisticated partial header
        # Using realistic HTTP fields
        header_part = random.choice([
            f"X-a: {random.randint(1,5000)}\r\n",
            f"User-Agent: {bot.ua[:10]}...\r\n", # Partial UA
            f"Referer: https://google.com/search?q={random.randint(1,100)}\r\n",
            f"Cookie: session_id={os.urandom(4).hex()}\r\n"
        ])
        
        pkt = IP(src=bot.ip, dst=TARGET_IP, ttl=bot.ttl) / \
              TCP(sport=bot.sport, dport=80, flags="PA", 
                  seq=bot.next_seq(len(header_part)), ack=100, 
                  window=bot.win) / \
              header_part
        
        pkt.time = timeline + wait_time # Packet is scheduled in the future
        pkts.append(pkt)
        
        if len(pkts) >= BATCH_SIZE:
            # Sort packets by time before writing to maintain realism
            pkts.sort(key=lambda x: float(x.time))
            wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
            pkts = []
            print(f"    -> Progress: {i}/{TOTAL_PACKETS}")

    if pkts: wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)

def gen_http_mimicry(filename="advanced_http_mimicry.pcap"):
    """
    Simulates 'Flash Crowd' attacks.
    Traffic looks 99% like valid users (GET /login), but volume is too high.
    Includes proper TCP PUSH flags and variable packet sizes.
    """
    print(f"[*] Generating HTTP Mimicry (Layer 7): {filename}...")
    pkts = []
    bots = [VirtualBot() for _ in range(800)]
    
    timeline = 1000.0
    
    for i in range(TOTAL_PACKETS):
        bot = random.choice(bots)
        
        # Use a Poisson Process for arrival times (Models human crowds)
        timeline += random.expovariate(10.0) # 10 arrivals per second avg
        
        path = random.choice(["/", "/login", "/image.jpg", "/api/v1/data"])
        
        # FULL VALID REQUEST
        http_payload = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {TARGET_IP}\r\n"
            f"User-Agent: {bot.ua}\r\n"
            f"Accept: text/html,application/xhtml+xml\r\n"
            f"Connection: keep-alive\r\n"
            f"\r\n"
        )
        
        pkt = IP(src=bot.ip, dst=TARGET_IP, ttl=bot.ttl) / \
              TCP(sport=bot.sport, dport=80, flags="PA", 
                  seq=bot.next_seq(len(http_payload)), ack=1, 
                  window=bot.win) / \
              http_payload
              
        pkt.time = timeline
        pkts.append(pkt)
        
        if len(pkts) >= BATCH_SIZE:
            wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)
            pkts = []
            print(f"    -> Progress: {i}/{TOTAL_PACKETS}")

    if pkts: wrpcap(f"{OUTPUT_DIR}/{filename}", pkts, append=True)

if __name__ == "__main__":
    # Clean old advanced files
    if os.path.exists(OUTPUT_DIR):
        print("Cleaning old advanced files...")
        for f in os.listdir(OUTPUT_DIR):
            os.remove(os.path.join(OUTPUT_DIR, f))
            
    print("--- STARTING ADVANCED 'HACKER-GRADE' GENERATION ---")
    gen_pareto_burst()
    gen_smart_slowloris()
    gen_http_mimicry()
    print("--- GENERATION COMPLETE. Ready for Analysis. ---")