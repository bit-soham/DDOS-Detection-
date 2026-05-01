#!/usr/bin/env python3
"""
simulate_attacks.py — Injects realistic attack + benign flow scenarios
into data/live_stream.jsonl for the monitor_realtime.py dashboard.

Run in Terminal 1:
  venv\Scripts\python.exe src\realtime\simulate_attacks.py

Then run in Terminal 2:
  venv\Scripts\python.exe src\realtime\monitor_realtime.py --model models\v2_no_sf
"""
import json, time, sys, os
import numpy as np
from pathlib import Path

RNG = np.random.default_rng(int(time.time()))
OUT = Path("data/live_stream.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)

# ── Flow generators ────────────────────────────────────────────────────────────

def _flows(n, victim_ip, proto, dport, ob_fn, rb_fn, cs, n_srcs, t_span=120.0):
    ts_vals  = np.sort(RNG.uniform(0, t_span, n)) + time.time()
    srcs     = RNG.integers(1, n_srcs + 1, size=n)
    ob       = np.array([ob_fn() for _ in range(n)], dtype=float)
    rb       = np.array([rb_fn() for _ in range(n)], dtype=float)
    rows = []
    for i in range(n):
        rows.append({
            "ts":          float(ts_vals[i]),
            "id.resp_h":  victim_ip,
            "proto_s":    proto,
            "conn_state": cs,
            "orig_bytes": float(ob[i]),
            "resp_bytes": float(rb[i]),
            "orig_pkts":  max(1, int(ob[i] / 60)),
            "resp_pkts":  max(0, int(rb[i] / 60)),
            "src_ip_hash": int(srcs[i]) % (2**20),
            "dst_port":   int(dport),
        })
    return rows

def _mix(rows, victim_ip, bg_frac=0.03, t_span=30.0):
    n_bg = max(20, int(len(rows) * bg_frac))
    bg   = _flows(n_bg, victim_ip, "tcp", 443,
                  lambda: RNG.integers(200, 3000),
                  lambda: RNG.integers(500, 8000), "SF", 500, t_span)
    return rows + bg

# ── Attack scenarios ───────────────────────────────────────────────────────────

VICTIM_IPS = {
    "victim_1": "192.168.50.4",
    "victim_2": "192.168.50.5",
    "victim_3": "192.168.50.6",
}

BENIGN_IP = "192.168.50.10"

def gen_normal(victim_ip):
    rows = []
    rows += _flows(500, victim_ip, "tcp", 443,
                   lambda: RNG.integers(200,8000),
                   lambda: RNG.integers(500,40000), "SF", 1000)
    rows += _flows(200, victim_ip, "udp", 53,
                   lambda: RNG.integers(30,80),
                   lambda: RNG.integers(80,400), "SF", 300)
    rows += _flows(100, victim_ip, "tcp", 22,
                   lambda: RNG.integers(500,3000),
                   lambda: RNG.integers(500,3000), "SF", 30)
    return rows

def gen_syn_flood(victim_ip):
    return _mix(_flows(15000, victim_ip, "tcp", 80,
                       lambda: RNG.integers(40,60), lambda: 0, "S0", 1), victim_ip)

def gen_udp_flood(victim_ip):
    return _mix(_flows(15000, victim_ip, "udp", 12345,
                       lambda: RNG.integers(64,1500), lambda: 0, "S0", 2), victim_ip)

def gen_dns_amp(victim_ip):
    return _mix(_flows(8000, victim_ip, "udp", 53,
                       lambda: RNG.integers(28,45),
                       lambda: RNG.integers(3000,12000), "SF", 3), victim_ip, bg_frac=0.02)

def gen_ntp_amp(victim_ip):
    return _mix(_flows(8000, victim_ip, "udp", 123,
                       lambda: RNG.integers(48,80),
                       lambda: RNG.integers(5000,45000), "SF", 2), victim_ip, bg_frac=0.02)

def gen_mssql_amp(victim_ip):
    return _mix(_flows(8000, victim_ip, "udp", 1434,
                       lambda: RNG.integers(20,30),
                       lambda: RNG.integers(400,1400), "SF", 3), victim_ip, bg_frac=0.02)

def gen_snmp_amp(victim_ip):
    return _mix(_flows(8000, victim_ip, "udp", 161,
                       lambda: RNG.integers(60,80),
                       lambda: RNG.integers(2000,4000), "SF", 3), victim_ip, bg_frac=0.02)

def gen_ldap_amp(victim_ip):
    return _mix(_flows(6000, victim_ip, "udp", 389,
                       lambda: RNG.integers(60,80),
                       lambda: RNG.integers(2000,5000), "SF", 3), victim_ip, bg_frac=0.02)

def gen_slow_syn(victim_ip):
    """Slow SYN: below rule threshold — ML must catch this."""
    atk = _flows(4000, victim_ip, "tcp", 80,
                 lambda: RNG.integers(40,60), lambda: 0, "S0", 1)
    return _mix(atk, victim_ip, bg_frac=0.05)

def gen_webddos(victim_ip):
    return _mix(_flows(20000, victim_ip, "tcp", 80,
                       lambda: RNG.integers(200,600),
                       lambda: RNG.integers(1000,5000), "SF", 3), victim_ip, bg_frac=0.02)

# ── Scenario sequence ─────────────────────────────────────────────────────────

SCENARIOS = [
    # (label, generator, victim_key, duration_s)
    ("Normal traffic",       gen_normal,    "victim_1", 20),
    ("Normal traffic",       gen_normal,    "victim_2", 20),
    ("Normal traffic",       gen_normal,    "victim_3", 20),
    ("SYN flood",            gen_syn_flood, "victim_1", 25),
    ("Normal traffic",       gen_normal,    "victim_2", 25),
    ("UDP flood",            gen_udp_flood, "victim_2", 25),
    ("Normal traffic",       gen_normal,    "victim_1", 25),
    ("DNS amplification",    gen_dns_amp,   "victim_3", 25),
    ("NTP amplification",    gen_ntp_amp,   "victim_1", 25),
    ("Normal traffic",       gen_normal,    "victim_3", 20),
    ("MSSQL amplification",  gen_mssql_amp, "victim_2", 25),
    ("SNMP amplification",   gen_snmp_amp,  "victim_3", 25),
    ("LDAP amplification",   gen_ldap_amp,  "victim_1", 25),
    ("Slow SYN (evasion)",   gen_slow_syn,  "victim_2", 25),
    # ("WebDDoS",              gen_webddos,   "victim_3", 25),
    ("Normal traffic",       gen_normal,    "victim_1", 20),
    ("Normal traffic",       gen_normal,    "victim_2", 20),
    ("Normal traffic",       gen_normal,    "victim_3", 20),
]

# ── Writer ────────────────────────────────────────────────────────────────────

def write_flows(rows, scenario_label, victim_key):
    with open(OUT, "a") as f:
        for row in sorted(rows, key=lambda r: r["ts"]):
            row["_scenario"]   = scenario_label
            row["_victim_key"] = victim_key
            f.write(json.dumps(row) + "\n")

def main():
    # Clear old stream
    OUT.write_text("")
    print(f"[sim] Writing to {OUT}")
    print("[sim] Scenarios cycle through automatically.")
    print("[sim] Run monitor_realtime.py in a second terminal.\n")
    print(f"{'='*60}")

    cycle = 0
    while True:
        for label, gen_fn, victim_key, duration in SCENARIOS:
            victim_ip = VICTIM_IPS[victim_key]
            is_atk    = label != "Normal traffic"
            tag       = "[ATTACK]" if is_atk else "[benign]"
            print(f"\n  {tag} {label:28s} → {victim_ip}  ({duration}s)")

            # Generate and write the burst of flows
            rows = gen_fn(victim_ip)
            write_flows(rows, label, victim_key)
            print(f"  Wrote {len(rows):,} flows")

            time.sleep(duration)

        cycle += 1
        print(f"\n[sim] Cycle {cycle} complete — restarting sequence ...\n{'='*60}")


if __name__ == "__main__":
    main()
