#!/usr/bin/env python3
"""
track_performance.py — 30-minute checkpoint tracker for the live DDoS simulation.

Reads data/perf_log.jsonl (written by monitor_realtime.py) and generates
4-panel checkpoint graphs every 30 minutes (or on demand with Ctrl+C).

Run in Terminal 3:
  venv/Scripts/python.exe src/realtime/track_performance.py

Outputs to: results/realtime_tracking/checkpoint_HH_MM/
"""
import json, time, sys, signal, os
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

PERF_LOG      = Path("data/perf_log.jsonl")
OUT_DIR       = Path("results/realtime_tracking")
CHECKPOINT_S  = 30 * 60   # 30 minutes

# Known benign scenarios (ground truth = 0)
BENIGN_NAMES = {"Normal traffic", "Flash crowd", "waiting...", ""}

# Color map per scenario
SCENARIO_COLORS = {
    "Normal traffic":       "#1f6feb",
    "Flash crowd":          "#388bfd",
    "SYN flood":            "#f85149",
    "UDP flood":            "#ff7b72",
    "DNS amplification":    "#ffa657",
    "NTP amplification":    "#ffb74d",
    "MSSQL amplification":  "#d2a8ff",
    "SNMP amplification":   "#c3a6ff",
    "LDAP amplification":   "#a371f7",
    "Slow SYN (evasion)":   "#ff4444",
    "WebDDoS":              "#f78166",
}

def load_log(since_ts=0.0):
    rows = []
    if not PERF_LOG.exists():
        return rows
    try:
        with open(PERF_LOG, "r") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    r = json.loads(line)
                    if r["ts"] >= since_ts:
                        rows.append(r)
                except Exception:
                    pass
    except Exception:
        pass
    return rows

def compute_stats(rows):
    """Compute detection statistics from a list of log rows."""
    by_scenario = defaultdict(lambda: {"tp":0,"fp":0,"tn":0,"fn":0,"scores":[]})
    tp = fp = tn = fn = 0
    for r in rows:
        predicted = r["alert"]
        actual    = bool(r["gt"])
        sc        = r["score"]
        name      = r["scenario"] or "Normal traffic"
        by_scenario[name]["scores"].append(sc)
        if actual and predicted:      by_scenario[name]["tp"] += 1; tp += 1
        elif actual and not predicted: by_scenario[name]["fn"] += 1; fn += 1
        elif not actual and predicted: by_scenario[name]["fp"] += 1; fp += 1
        else:                          by_scenario[name]["tn"] += 1; tn += 1
    total_att = tp + fn
    total_ben = tn + fp
    recall    = tp / max(total_att, 1)
    fpr       = fp / max(total_ben, 1)
    precision = tp / max(tp + fp, 1)
    return by_scenario, {"tp":tp,"fp":fp,"tn":tn,"fn":fn,
                         "recall":recall,"fpr":fpr,"precision":precision,
                         "total":len(rows)}

def make_checkpoint(rows, checkpoint_num, t_start):
    """Generate 4-panel checkpoint plot from collected log rows."""
    if not rows:
        print("[tracker] No data yet — skipping checkpoint."); return

    label = datetime.now().strftime("%H_%M")
    out   = OUT_DIR / f"checkpoint_{label}"
    out.mkdir(parents=True, exist_ok=True)

    by_scen, overall = compute_stats(rows)
    ts_arr = np.array([r["ts"] for r in rows])
    t_rel  = ts_arr - t_start   # seconds since tracker started

    # ── Figure ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 14), facecolor="#0d1117")
    fig.suptitle(
        f"DDoS Monitor — 30-min Checkpoint #{checkpoint_num}  |  "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
        f"Recall={overall['recall']*100:.1f}%  FPR={overall['fpr']*100:.1f}%",
        color="#e6edf3", fontsize=14, fontweight="bold", y=0.98
    )

    axes = fig.subplots(2, 2)
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        ax.xaxis.label.set_color("#8b949e")
        ax.yaxis.label.set_color("#8b949e")
        ax.title.set_color("#e6edf3")
        for sp in ax.spines.values(): sp.set_edgecolor("#30363d")

    # ── Panel 1: Score Timeline per IP ─────────────────────────────────────────
    ax1 = axes[0, 0]
    ax1.set_title("ML Score Timeline (all IPs)")
    ips = sorted(set(r["ip"] for r in rows))
    ip_colors = ["#58a6ff", "#3fb950", "#f0883e"]
    for i, ip in enumerate(ips):
        ip_rows  = [r for r in rows if r["ip"] == ip]
        ip_ts    = np.array([r["ts"] for r in ip_rows]) - t_start
        ip_scores= np.array([r["score"] for r in ip_rows])
        c = ip_colors[i % len(ip_colors)]
        ax1.plot(ip_ts / 60, ip_scores, color=c, lw=1.2, alpha=0.8, label=ip.split(".")[-1])
        ax1.fill_between(ip_ts / 60, ip_scores, alpha=0.1, color=c)
    ax1.axhline(0.15, color="#f85149", ls="--", lw=1, alpha=0.7, label="sim_thr=0.15")
    ax1.set_xlabel("Minutes since start"); ax1.set_ylabel("ML Score")
    ax1.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3",
               loc="upper right", fontsize=8)
    ax1.set_ylim(-0.02, max(0.8, (np.array([r["score"] for r in rows]).max() + 0.1)))
    ax1.grid(alpha=0.12, color="#30363d")

    # ── Panel 2: Per-Scenario Detection Rate ───────────────────────────────────
    ax2 = axes[0, 1]
    ax2.set_title("Detection Rate per Scenario")
    scen_names = [s for s in by_scen if s not in BENIGN_NAMES]
    ben_names  = [s for s in by_scen if s in BENIGN_NAMES]
    # For attack scenarios: detection rate = tp / (tp + fn)
    det_rates = []
    colors_bar = []
    names_bar  = []
    for n in scen_names:
        d = by_scen[n]
        total = d["tp"] + d["fn"]
        if total == 0: continue
        rate = d["tp"] / total
        det_rates.append(rate * 100)
        colors_bar.append(SCENARIO_COLORS.get(n, "#8b949e"))
        names_bar.append(n.replace(" amplification", " amp").replace(" (evasion)", "*"))
    # False positive rate for benign
    for n in ben_names:
        d = by_scen[n]
        total = d["fp"] + d["tn"]
        if total == 0: continue
        rate = d["fp"] / total
        det_rates.append(rate * 100)
        colors_bar.append("#1f6feb")
        names_bar.append(f"{n} (FPR)")
    if det_rates:
        x  = np.arange(len(det_rates))
        bars = ax2.bar(x, det_rates, color=colors_bar, alpha=0.85)
        ax2.set_xticks(x); ax2.set_xticklabels(names_bar, rotation=30, ha="right", fontsize=8)
        ax2.set_ylabel("Detection / FP Rate (%)"); ax2.set_ylim(0, 115)
        ax2.axhline(70, color="#f0883e", ls="--", lw=1, alpha=0.7, label="target 70%")
        ax2.axhline(5,  color="#3fb950", ls=":", lw=1, alpha=0.7, label="FP limit 5%")
        for bar, rate in zip(bars, det_rates):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                     f"{rate:.0f}%", ha="center", fontsize=7, color="#e6edf3")
        ax2.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)
    ax2.grid(axis="y", alpha=0.12, color="#30363d")

    # ── Panel 3: Score Distribution (benign vs attack) ─────────────────────────
    ax3 = axes[1, 0]
    ax3.set_title("Score Distribution: Benign vs Attack")
    ben_scores = [r["score"] for r in rows if r["gt"] == 0]
    att_scores = [r["score"] for r in rows if r["gt"] == 1]
    bins = np.linspace(0, max(0.8, max(att_scores + [0.1])), 50)
    if ben_scores:
        ax3.hist(ben_scores, bins=bins, color="#3fb950", alpha=0.6, label=f"Benign (n={len(ben_scores)})", density=True)
    if att_scores:
        ax3.hist(att_scores, bins=bins, color="#f85149", alpha=0.6, label=f"Attack (n={len(att_scores)})", density=True)
    ax3.axvline(0.15, color="#ffa657", ls="--", lw=1.5, label="sim_thr=0.15")
    ax3.set_xlabel("ML Score"); ax3.set_ylabel("Density")
    ax3.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=9)
    ax3.grid(alpha=0.12, color="#30363d")

    # ── Panel 4: Cumulative TP/FP/FN over time ─────────────────────────────────
    ax4 = axes[1, 1]
    ax4.set_title("Cumulative Counts Over Time")
    cum_tp = np.cumsum([1 if r["gt"]==1 and r["alert"] else 0 for r in rows])
    cum_fn = np.cumsum([1 if r["gt"]==1 and not r["alert"] else 0 for r in rows])
    cum_fp = np.cumsum([1 if r["gt"]==0 and r["alert"] else 0 for r in rows])
    t_mins = t_rel / 60
    ax4.plot(t_mins, cum_tp, color="#3fb950", lw=2, label="True Positives (attacks caught)")
    ax4.plot(t_mins, cum_fn, color="#f85149", lw=2, label="False Negatives (attacks missed)")
    ax4.plot(t_mins, cum_fp, color="#ffa657", lw=2, label="False Positives (benign flagged)")
    ax4.set_xlabel("Minutes since start"); ax4.set_ylabel("Cumulative count")
    ax4.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)
    ax4.grid(alpha=0.12, color="#30363d")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = out / "checkpoint.png"
    plt.savefig(path, dpi=160, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    # ── Traffic volume graph ────────────────────────────────────────────────────
    try:
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("pt", "src/realtime/plot_traffic.py")
        pt   = importlib.util.module_from_spec(spec); spec.loader.exec_module(pt)
        stream_rows = pt.load_stream()
        if stream_rows:
            pt.plot_traffic(stream_rows, bin_secs=10, save_path=out / "traffic.png")
    except Exception as e:
        print(f"  [warn] traffic graph skipped: {e}")

    # ── Text summary ───────────────────────────────────────────────────────────
    summary_lines = [
        f"=== CHECKPOINT #{checkpoint_num} — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===",
        f"  Total inferences : {overall['total']}",
        f"  True Positives   : {overall['tp']}",
        f"  False Negatives  : {overall['fn']}",
        f"  False Positives  : {overall['fp']}",
        f"  True Negatives   : {overall['tn']}",
        f"  Recall           : {overall['recall']*100:.1f}%",
        f"  Precision        : {overall['precision']*100:.1f}%",
        f"  False Positive R : {overall['fpr']*100:.1f}%",
        "",
        "  Per-Scenario Results:",
    ]
    for n, d in sorted(by_scen.items()):
        if n in BENIGN_NAMES:
            fpr_s = d["fp"] / max(d["fp"]+d["tn"], 1)
            summary_lines.append(f"    {n:30s}: FPR={fpr_s*100:.1f}%  (n={d['fp']+d['tn']})")
        else:
            dr = d["tp"] / max(d["tp"]+d["fn"], 1)
            summary_lines.append(f"    {n:30s}: DR={dr*100:.1f}%   (n={d['tp']+d['fn']})")
    summary = "\n".join(summary_lines)
    (out / "summary.txt").write_text(summary)
    print(f"\n[tracker] Checkpoint #{checkpoint_num} saved → {out}")
    print(f"  Files: checkpoint.png  |  traffic.png  |  summary.txt")
    print(summary)
    return out

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PERF_LOG.parent.mkdir(parents=True, exist_ok=True)

    print(f"[tracker] Watching {PERF_LOG}")
    print(f"[tracker] Checkpoint every {CHECKPOINT_S//60} minutes → {OUT_DIR}")
    print("[tracker] Press Ctrl+C to force a checkpoint and exit.\n")

    t_start       = time.time()
    last_check    = t_start
    checkpoint_n  = 0
    all_rows      = []

    # Handle Ctrl+C as "force checkpoint now"
    forced = [False]
    def _sigint(sig, frame):
        forced[0] = True
    signal.signal(signal.SIGINT, _sigint)

    while True:
        # Read new rows since last poll
        new_rows = load_log(since_ts=last_check - 2)  # 2s overlap to avoid misses
        for r in new_rows:
            if not any(x["ts"] == r["ts"] and x["ip"] == r["ip"] for x in all_rows[-200:]):
                all_rows.append(r)

        now = time.time()
        due = (now - last_check) >= CHECKPOINT_S

        if due or forced[0]:
            checkpoint_n += 1
            make_checkpoint(all_rows, checkpoint_n, t_start)
            last_check = now
            if forced[0]:
                print("\n[tracker] Forced checkpoint on Ctrl+C — exiting.")
                break

        # Print a live status line every 30s
        elapsed = int(now - t_start)
        next_cp = int(CHECKPOINT_S - (now - last_check))
        n_rows  = len(all_rows)
        att_r   = sum(1 for r in all_rows if r["gt"]==1 and r["alert"])
        att_t   = sum(1 for r in all_rows if r["gt"]==1)
        ben_fp  = sum(1 for r in all_rows if r["gt"]==0 and r["alert"])
        ben_t   = sum(1 for r in all_rows if r["gt"]==0)
        dr_str  = f"{100*att_r/max(att_t,1):.0f}%" if att_t else "n/a"
        fp_str  = f"{100*ben_fp/max(ben_t,1):.1f}%" if ben_t else "n/a"
        print(f"\r[tracker] +{elapsed//60:02d}m  rows={n_rows}  DR={dr_str}  FPR={fp_str}  next checkpoint in {next_cp//60}m{next_cp%60:02d}s   ", end="", flush=True)
        time.sleep(15)


if __name__ == "__main__":
    main()
