#!/usr/bin/env python3
"""
monitor_realtime.py — Live DDoS Detection Dashboard (v2_no_sf model)

Terminal 1:  venv/Scripts/python.exe src/realtime/simulate_attacks.py
Terminal 2:  venv/Scripts/python.exe src/realtime/monitor_realtime.py --model models/v2_no_sf
"""
import argparse, importlib.util, json, sys, threading, time, traceback, warnings
import numpy as np, pandas as pd
import xgboost as xgb, lightgbm as lgb
from collections import deque
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from src.pipeline.features import engineer_features, normalize_features, ALL_BASE_NAMES

from rich.console import Console
from rich.table   import Table
from rich.live    import Live
from rich.panel   import Panel
from rich.text    import Text
from rich         import box

STREAM_FILE     = Path("data/live_stream.jsonl")
BUFFER_SECS     = 130.0  # hold 120s of flows (matches simulator t_span) + margin
INFER_INTERVAL  = 2.5    # seconds between scoring each IP
REFRESH_HZ      = 2      # dashboard refresh rate

# ── Load pipeline helpers ──────────────────────────────────────────────────────

def _load_bw():
    spec = importlib.util.spec_from_file_location("bw", "src/pipeline/01_build_windows.py")
    bw   = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bw)
    return bw

# ── Stage-1 rules ─────────────────────────────────────────────────────────────

def stage1_check(X_eng, eng_cols):
    cm = {c: i for i, c in enumerate(eng_cols)}
    def f(n): return X_eng[:, cm[n]] if n in cm else np.zeros(len(X_eng))

    rules = {
        "SYN flood":    (f("w60s_syn_frac")       > 0.55) & (f("w60s_frac_zero_resp") > 0.55) & (f("w60s_flow_rate") > 30),
        "UDP flood":    (f("w60s_frac_udp")        > 0.75) & (f("w60s_frac_zero_resp") > 0.55) & (f("w60s_flow_rate") > 30),
        "DNS amp":      (f("w60s_dns_frac")        > 0.50) & (f("w60s_byte_ratio")     > 4),
        "NTP amp":      (f("w60s_ntp_frac")        > 0.50) & (f("w60s_byte_ratio")     > 15),
        "UDP amp":      (f("w60s_frac_udp")        > 0.50) & (f("w60s_byte_ratio")     > 8),
        "Port scan":    (f("w60s_frac_zero_resp")  > 0.85) & (f("w60s_H_src_ip")       < 1.0) & (f("w60s_flow_rate") > 20),
        "Generic flood":(f("w60s_frac_zero_resp")  > 0.80) & (f("w60s_flow_rate")      > 150),
    }

    fired_name = "-"
    fired_any  = False
    for name, mask in rules.items():
        if mask.any():
            fired_any  = True
            fired_name = name
            break
    return fired_any, fired_name

# ── Victim state ──────────────────────────────────────────────────────────────

class VictimState:
    def __init__(self, ip):
        self.ip          = ip
        self.flows       = []
        self.last_infer  = 0.0
        self.score       = 0.0
        self.s1_fired    = False
        self.s2_fired    = False
        self.alert       = False
        self.rule_name   = "-"
        self.scenario    = "waiting..."
        self.n_windows   = 0
        self.score_hist  = deque(maxlen=30)
        self.alerts_log  = deque(maxlen=8)
        self.last_error  = ""
        self.lock        = threading.Lock()
        self._last_scen  = ""

    def add_flow(self, row):
        with self.lock:
            new_scen = row.get("_scenario", "")
            # Clear buffer when scenario changes to avoid bleed
            if new_scen and new_scen != self._last_scen and self._last_scen:
                self.flows = []
                self.score = 0.0
                self.alert = False
                self.s1_fired = False
                self.s2_fired = False
                self.rule_name = "-"
            self._last_scen = new_scen
            self.scenario   = new_scen or self.scenario
            self.flows.append(row)
            # Keep only recent flows
            cutoff = time.time() - BUFFER_SECS
            self.flows = [r for r in self.flows if r["ts"] >= cutoff]

# ── Detector ──────────────────────────────────────────────────────────────────

class Detector:
    def __init__(self, model_dir):
        md = Path(model_dir)
        with open(md / "feature_cols.json") as f: self.feat_cols = json.load(f)
        with open(md / "meta.json")          as f: meta = json.load(f)
        self.bst_xgb = xgb.Booster(); self.bst_xgb.load_model(md / "xgb.json")
        self.bst_lgb = lgb.Booster(model_file=str(md / "lgb.txt"))
        self.wx      = meta["blend_weights"]["xgb"]
        self.wl      = meta["blend_weights"]["lgb"]
        self.thr     = meta["best_threshold"]
        self.sim_thr = 0.15
        self.bw      = _load_bw()
        print(f"[model] {len(self.feat_cols)} features | thr={self.thr:.3f} | sim_thr={self.sim_thr}")

    def score(self, flows_list):
        df             = pd.DataFrame(flows_list)
        df["id.resp_h"] = "victim"
        rows           = self.bw.process_dst_fast("victim", df, None, 2.0, is_benign=True)
        if not rows:
            return 0.0, False, "-"

        X_raw           = np.stack([r["vec"] for r in rows]).astype(np.float32)
        X_eng, eng_cols = engineer_features(X_raw, ALL_BASE_NAMES)
        X_norm          = normalize_features(X_eng, eng_cols)

        s1_fired, rule_name = stage1_check(X_eng, eng_cols)

        cm   = {c: i for i, c in enumerate(eng_cols)}
        X_al = np.zeros((X_norm.shape[0], len(self.feat_cols)), np.float32)
        for j, fc in enumerate(self.feat_cols):
            if fc in cm: X_al[:, j] = X_norm[:, cm[fc]]

        dm    = xgb.DMatrix(X_al, feature_names=self.feat_cols)
        p_xgb = self.bst_xgb.predict(dm)
        p_lgb = self.bst_lgb.predict(X_al)
        s2_sc = self.wx * p_xgb + self.wl * p_lgb
        s2_fired = bool((s2_sc >= self.sim_thr).any())

        if s1_fired and not s2_fired:
            detected_type = f"[S1] {rule_name}"
        elif s2_fired and not s1_fired:
            detected_type = "[S2] ML-detected"
        elif s1_fired and s2_fired:
            detected_type = f"[S1+S2] {rule_name}"
        else:
            detected_type = "-"

        return float(s2_sc.mean()), s1_fired or s2_fired, detected_type

# ── Background threads ────────────────────────────────────────────────────────

def tail_stream(victim_states, stop_event):
    STREAM_FILE.touch()
    pos = STREAM_FILE.stat().st_size
    while not stop_event.is_set():
        try:
            with open(STREAM_FILE, "r") as f:
                f.seek(pos)
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        row = json.loads(line)
                        ip  = row.get("id.resp_h", "unknown")
                        if ip not in victim_states:
                            victim_states[ip] = VictimState(ip)
                        victim_states[ip].add_flow(row)
                    except Exception:
                        pass
                pos = f.tell()
        except Exception:
            pass
        time.sleep(0.15)


def inference_loop(victim_states, detector, stop_event):
    while not stop_event.is_set():
        now = time.time()
        for ip, state in list(victim_states.items()):
            if now - state.last_infer < INFER_INTERVAL:
                continue
            with state.lock:
                flows = list(state.flows)
            if len(flows) < 8:
                continue
            try:
                sc, alert, dtype = detector.score(flows)
                state.score      = sc
                state.alert      = alert
                state.rule_name  = dtype
                state.n_windows += 1
                state.score_hist.append(sc)
                state.last_infer = now
                state.last_error = ""
                if alert:
                    state.alerts_log.append(
                        (time.strftime("%H:%M:%S"), sc, dtype, state.scenario))
                # ── Write to performance log for tracker ──────────────────
                ground_truth = 0 if state.scenario in ("Normal traffic", "waiting...") else 1
                try:
                    with open(Path("data/perf_log.jsonl"), "a") as pf:
                        pf.write(json.dumps({
                            "ts":       now,
                            "ip":       ip,
                            "scenario": state.scenario,
                            "score":    round(sc, 4),
                            "alert":    bool(alert),
                            "dtype":    dtype,
                            "gt":       ground_truth,
                        }) + "\n")
                except Exception:
                    pass
            except Exception:
                state.last_error = traceback.format_exc().splitlines()[-1]
        time.sleep(0.3)

# ── Dashboard ─────────────────────────────────────────────────────────────────

BAR = 18

def _bar(score, alert):
    n = int(score * BAR)
    b = "█" * n + "░" * (BAR - n)
    c = "bold red" if alert else ("yellow" if score > 0.35 else "green")
    t = Text()
    t.append(f"[{b}] {score*100:4.1f}%", style=c)
    return t

def _spark(hist):
    S = " ▁▂▃▄▅▆▇█"
    return "".join(S[min(int(v * 8), 8)] for v in list(hist)[-20:])

def _status(state):
    if state.alert:         return Text("⚠ ATTACK!", style="bold red")
    if state.score > 0.30:  return Text("? SUSPECT",  style="bold yellow")
    return                         Text("✓ CLEAN",    style="bold green")

def build_dashboard(victim_states, detector, t0):
    n_alert  = sum(1 for s in victim_states.values() if s.alert)
    runtime  = int(time.time() - t0)

    tbl = Table(box=box.SIMPLE_HEAD, expand=True,
                header_style="bold cyan", border_style="grey30", show_lines=False)
    tbl.add_column("Victim IP",   width=16)
    tbl.add_column("Win",         width=4,  justify="right")
    tbl.add_column("ML Score",    width=26)
    tbl.add_column("Trend",       width=22)
    tbl.add_column("Status",      width=11)
    tbl.add_column("Detection",   width=20)
    tbl.add_column("Scenario",    width=22)

    for state in sorted(victim_states.values(), key=lambda s: (-s.alert, -s.score)):
        err_hint = f" [dim red]{state.last_error[:25]}[/]" if state.last_error else ""
        scen_txt = Text(state.scenario, style="bold red" if state.alert else "dim italic")
        tbl.add_row(
            f"[cyan]{state.ip}[/]",
            str(state.n_windows),
            _bar(state.score, state.alert),
            _spark(state.score_hist),
            _status(state),
            state.rule_name + err_hint,
            scen_txt,
            style="on grey11" if state.alert else "",
        )

    # Alert log
    all_alerts = []
    for s in victim_states.values():
        all_alerts.extend([(t, s.ip, sc, dt, sc2) for t, sc, dt, sc2 in s.alerts_log])
    all_alerts.sort(reverse=True)

    log = Text()
    if all_alerts:
        for ts, ip, sc, dtype, scen in all_alerts[:5]:
            log.append(f"  {ts} ", style="dim")
            log.append("ATTACK ", style="bold red")
            log.append(f"{ip:16s} ", style="cyan")
            log.append(f"{dtype:22s} ", style="yellow")
            log.append(f"score={sc:.3f}  [{scen}]\n", style="white")
    else:
        log.append("  No alerts yet — waiting for attack scenarios ...", style="dim")

    from rich.console import Group
    hdr = ("bold red" if n_alert else "bold green")
    return Panel(
        Group(tbl, Panel(log, title="Recent Alerts", border_style="grey30", padding=(0,1))),
        title="[bold white] DDoS Detection Monitor — Two-Stage Pipeline [/]",
        subtitle=(
            f"[dim]Runtime {runtime}s[/]  |  [dim]IPs: {len(victim_states)}[/]  |  "
            f"[dim]Buffer: {BUFFER_SECS:.0f}s  sim_thr={detector.sim_thr}[/]  |  "
            f"[{hdr}]Alerts: {n_alert}[/]"
        ),
        border_style="red" if n_alert else "blue",
        padding=(0, 1),
    )

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/v2_no_sf")
    args = ap.parse_args()

    print("[monitor] Loading model ...")
    detector      = Detector(args.model)
    victim_states = {}
    stop_event    = threading.Event()
    t0            = time.time()

    threading.Thread(target=tail_stream,    args=(victim_states, stop_event), daemon=True).start()
    threading.Thread(target=inference_loop, args=(victim_states, detector, stop_event), daemon=True).start()

    print("[monitor] Dashboard starting — press Ctrl+C to stop.\n")
    time.sleep(1.0)

    console = Console()
    try:
        with Live(console=console, refresh_per_second=REFRESH_HZ, screen=True) as live:
            while True:
                live.update(build_dashboard(victim_states, detector, t0))
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        console.print("\n[bold green]Monitor stopped.[/]")


if __name__ == "__main__":
    main()
