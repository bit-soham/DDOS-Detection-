#!/usr/bin/env python3
"""
plot_traffic.py — Instant traffic volume graph from live_stream.jsonl.

Shows flows/sec and bytes/sec over time with colored scenario bands.
Attack phases appear as clear spikes above the benign baseline.

Run anytime:
  venv/Scripts/python.exe src/realtime/plot_traffic.py
  venv/Scripts/python.exe src/realtime/plot_traffic.py --bin 10  (10-second bins)
  venv/Scripts/python.exe src/realtime/plot_traffic.py --last 30  (last 30 minutes only)
"""
import argparse, json, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

STREAM_FILE = Path("data/live_stream.jsonl")
OUT_DIR     = Path("results/realtime_tracking")

BENIGN_NAMES = {"Normal traffic", "Flash crowd", "waiting...", ""}

SCENARIO_COLORS = {
    "Normal traffic":        "#1f6feb",
    "Flash crowd":           "#388bfd",
    "SYN flood":             "#f85149",
    "UDP flood":             "#ff7b72",
    "DNS amplification":     "#ffa657",
    "NTP amplification":     "#e3b341",
    "MSSQL amplification":   "#d2a8ff",
    "SNMP amplification":    "#c3a6ff",
    "LDAP amplification":    "#a371f7",
    "Slow SYN (evasion)":    "#ff0000",
    "WebDDoS":               "#f78166",
}

def load_stream(last_minutes=None):
    rows = []
    if not STREAM_FILE.exists():
        print(f"[!] {STREAM_FILE} not found — start simulate_attacks.py first.")
        return rows
    cutoff = (time.time() - last_minutes * 60) if last_minutes else 0.0
    with open(STREAM_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                r = json.loads(line)
                if r.get("ts", 0) >= cutoff:
                    rows.append(r)
            except Exception:
                pass
    return rows

def bin_traffic(rows, bin_secs=5):
    """Aggregate rows into time bins. Returns bin timestamps and metrics."""
    if not rows: return [], [], [], [], []

    t0   = min(r["ts"] for r in rows)
    tmax = max(r["ts"] for r in rows)
    n_bins = int((tmax - t0) / bin_secs) + 1

    flows_per_bin  = np.zeros(n_bins)
    bytes_per_bin  = np.zeros(n_bins)
    bin_scenario   = [""] * n_bins   # dominant scenario per bin
    bin_scen_count = [defaultdict(int) for _ in range(n_bins)]

    for r in rows:
        idx = int((r["ts"] - t0) / bin_secs)
        idx = min(idx, n_bins - 1)
        flows_per_bin[idx] += 1
        ob = r.get("orig_bytes", 0) or 0
        rb = r.get("resp_bytes", 0) or 0
        bytes_per_bin[idx] += ob + rb
        sc = r.get("_scenario", "Normal traffic") or "Normal traffic"
        bin_scen_count[idx][sc] += 1

    bin_times = np.array([t0 + i * bin_secs for i in range(n_bins)])
    for i in range(n_bins):
        if bin_scen_count[i]:
            bin_scenario[i] = max(bin_scen_count[i], key=bin_scen_count[i].get)

    # Convert to rates (per second)
    flows_rate = flows_per_bin / bin_secs
    bytes_rate = bytes_per_bin / bin_secs / 1024  # KB/s

    return bin_times, flows_rate, bytes_rate, bin_scenario, t0

def plot_traffic(rows, bin_secs=5, save_path=None):
    if not rows:
        print("[!] No data to plot."); return None

    bin_times, flows_rate, bytes_rate, bin_scenario, t0 = bin_traffic(rows, bin_secs)
    t_mins = (bin_times - t0) / 60

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 9), facecolor="#0d1117",
                                    sharex=True)
    fig.patch.set_facecolor("#0d1117")

    title_time = datetime.now().strftime("%Y-%m-%d %H:%M")
    fig.suptitle(
        f"Simulated Network Traffic  |  {title_time}  |  "
        f"Bin size: {bin_secs}s  |  Total flows: {len(rows):,}",
        color="#e6edf3", fontsize=13, fontweight="bold"
    )

    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        ax.yaxis.label.set_color("#8b949e")
        ax.title.set_color("#e6edf3")
        for sp in ax.spines.values(): sp.set_edgecolor("#30363d")
        ax.grid(alpha=0.15, color="#30363d")

    # ── Colored scenario background bands ──────────────────────────────────────
    # Find contiguous runs of same scenario and shade them
    def shade_scenarios(ax):
        if not bin_scenario: return
        i = 0
        while i < len(bin_scenario):
            sc = bin_scenario[i]
            j  = i + 1
            while j < len(bin_scenario) and bin_scenario[j] == sc:
                j += 1
            color   = SCENARIO_COLORS.get(sc, "#1f6feb")
            is_atk  = sc not in BENIGN_NAMES
            alpha   = 0.18 if is_atk else 0.07
            ax.axvspan(t_mins[i], t_mins[min(j, len(t_mins)-1)],
                       color=color, alpha=alpha, zorder=0)
            # Label the band at the top
            mid = (t_mins[i] + t_mins[min(j-1, len(t_mins)-1)]) / 2
            if j - i > 2:  # only label if wide enough
                ax.text(mid, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1,
                        sc.replace(" amplification", "\namp").replace(" (evasion)", "*"),
                        ha="center", va="top", fontsize=7,
                        color=color, alpha=0.9, rotation=0, zorder=5)
            i = j

    # ── Panel 1: Flows per second ───────────────────────────────────────────────
    ax1.set_title("Traffic Volume — Flows per Second")
    ax1.plot(t_mins, flows_rate, color="#58a6ff", lw=1.5, zorder=3)
    ax1.fill_between(t_mins, flows_rate, alpha=0.25, color="#58a6ff", zorder=2)
    # Benign baseline (mean of benign bins)
    ben_mask = np.array([s in BENIGN_NAMES for s in bin_scenario])
    if ben_mask.sum() > 0:
        baseline = np.median(flows_rate[ben_mask])
        ax1.axhline(baseline, color="#3fb950", ls="--", lw=1.2,
                    alpha=0.7, label=f"Benign baseline: {baseline:.0f} flows/s")
        ax1.legend(facecolor="#21262d", edgecolor="#30363d",
                   labelcolor="#e6edf3", fontsize=9, loc="upper left")
    ax1.set_ylabel("Flows / second")
    shade_scenarios(ax1)

    # ── Panel 2: Bytes per second ───────────────────────────────────────────────
    ax2.set_title("Traffic Volume — KB per Second (total bytes)")
    ax2.plot(t_mins, bytes_rate, color="#f0883e", lw=1.5, zorder=3)
    ax2.fill_between(t_mins, bytes_rate, alpha=0.25, color="#f0883e", zorder=2)
    if ben_mask.sum() > 0:
        bline_bytes = np.median(bytes_rate[ben_mask])
        ax2.axhline(bline_bytes, color="#3fb950", ls="--", lw=1.2,
                    alpha=0.7, label=f"Benign baseline: {bline_bytes:.0f} KB/s")
        ax2.legend(facecolor="#21262d", edgecolor="#30363d",
                   labelcolor="#e6edf3", fontsize=9, loc="upper left")
    ax2.set_ylabel("KB / second")
    ax2.set_xlabel("Minutes since first flow")
    shade_scenarios(ax2)

    # ── Legend for scenario colors ──────────────────────────────────────────────
    seen_scens = sorted(set(s for s in bin_scenario if s))
    patches = []
    for sc in seen_scens:
        c   = SCENARIO_COLORS.get(sc, "#8b949e")
        lbl = sc.replace(" amplification", " amp")
        patches.append(mpatches.Patch(color=c, alpha=0.7, label=lbl))
    fig.legend(handles=patches, loc="lower center", ncol=min(len(patches), 6),
               facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3",
               fontsize=8, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.07, 1, 0.97])

    if save_path is None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts   = datetime.now().strftime("%H%M%S")
        save_path = OUT_DIR / f"traffic_{ts}.png"
    plt.savefig(save_path, dpi=160, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"[traffic] Saved -> {save_path}")
    return save_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin",  type=int, default=5,    help="Bin size in seconds (default 5)")
    ap.add_argument("--last", type=int, default=None, help="Only plot last N minutes")
    ap.add_argument("--out",  default=None,           help="Output file path")
    args = ap.parse_args()

    print(f"[traffic] Reading {STREAM_FILE} ...")
    rows = load_stream(last_minutes=args.last)
    print(f"[traffic] Loaded {len(rows):,} flow records")
    if not rows:
        return
    plot_traffic(rows, bin_secs=args.bin,
                 save_path=Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
