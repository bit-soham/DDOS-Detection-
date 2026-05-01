#!/usr/bin/env python3
"""
label_zeek_conn_with_cic_schedule.py

Create label_intervals.json for Zeek conn logs using the CIC-DDoS-2019 schedule.

Usage:
  python label_zeek_conn_with_cic_schedule.py --conn_dir /path/to/conn_logs \
       --out label_intervals.json

Notes:
 - By default this uses the known CIC-DDoS2019 windows:
     First Day windows (mapped to date 2018-03-11 by default)
     Second Day windows (mapped to date 2018-01-12 by default)
   You can override these dates or provide a JSON schedule file.
 - The script labels a flow as attack only if BOTH:
     1) flow ts is inside a scheduled window, and
     2) src IP (id.orig_h) is in the attacker IPs for that window.
 - If --any-src-labels-window is used, any flow whose ts falls in the window is labeled.
 - Output format: JSON list of { "target": <dst_ip>, "start": <epoch>, "end": <epoch>, "tag": "<attack_type>" }

Author: Assistant
"""
import argparse
from pathlib import Path
import gzip
import json
import datetime
import re
from collections import defaultdict
import math
import calendar

def parse_zeek_conn_iter(path):
    """Yield rows as dicts from a Zeek conn log (supports .gz)."""
    opener = gzip.open if path.suffix == ".gz" else open
    fields = None
    types = None
    with opener(path, "rt", errors="replace") as fh:
        for ln in fh:
            ln = ln.rstrip("\n")
            if not ln:
                continue
            if ln.startswith("#fields"):
                # line like: #fields \t ts \t uid \t ...
                parts = ln.split("\t")
                fields = [p.strip() for p in parts[1:]]
                continue
            if ln.startswith("#types"):
                parts = ln.split("\t")
                types = [p.strip() for p in parts[1:]]
                continue
            if ln.startswith("#"):
                continue
            if fields is None:
                # skip until we know fields
                continue
            parts = ln.split("\t")
            # pad if line shorter
            if len(parts) < len(fields):
                parts += [""] * (len(fields) - len(parts))
            row = dict(zip(fields, parts))
            yield row

def hhmm_to_epoch_range(date_str, hhmm_start, hhmm_end, tz=None, capture_tz_offset=-5):
    """
    date_str: 'YYYY-MM-DD'
    hhmm_start/end: 'HH:MM' or 'H:MM'
    capture_tz_offset: UTC offset of the capture timezone in hours.
                       CIC-DDoS2019 was captured in EST = -5.
    returns start_epoch, end_epoch as UTC Unix timestamps.

    Uses calendar.timegm (treats input as UTC) then subtracts the offset so that
    e.g. "09:43 EST" -> UTC epoch correctly regardless of the machine's local timezone.
    """
    def to_utc_epoch(d, hm):
        hh, mm = [int(x) for x in hm.split(":")]
        dt = datetime.datetime.strptime(d, "%Y-%m-%d").replace(hour=hh, minute=mm, second=0, microsecond=0)
        # calendar.timegm interprets the tuple as UTC (no local tz applied)
        utc_epoch = calendar.timegm(dt.timetuple())
        # shift: if capture was in EST (offset=-5), local 09:43 = UTC 14:43, so subtract offset
        return utc_epoch - capture_tz_offset * 3600
    s_e = to_utc_epoch(date_str, hhmm_start)
    e_e = to_utc_epoch(date_str, hhmm_end)
    if e_e < s_e:
        e_e += 86400
    return s_e, e_e

def merge_intervals(intervals, merge_gap=1.0):
    """
    intervals: list of (start,end)
    returns merged list of (start,end)
    """
    if not intervals:
        return []
    iv = sorted(intervals, key=lambda x: x[0])
    merged = []
    cur_s, cur_e = iv[0]
    for s,e in iv[1:]:
        if s <= cur_e + merge_gap:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged

# Built-in CIC-DDoS2019 windows (as you provided). By default map:
#  - FIRST_DAY -> 2018-03-11 (user said first day is 03-11)
#  - SECOND_DAY -> 2018-01-12
CIC_WINDOWS = {
    "FIRST_DAY": [
        ("PortMap",  "09:43", "09:51"),
        ("NetBIOS",  "10:00", "10:09"),
        ("LDAP",     "10:21", "10:30"),
        ("MSSQL",    "10:33", "10:42"),
        ("UDP",      "10:53", "11:03"),
        ("UDP-Lag",  "11:14", "11:24"),
        ("SYN",      "11:28", "17:35"),
    ],
    "SECOND_DAY": [
        ("NTP",      "10:35", "10:45"),
        ("DNS",      "10:52", "11:05"),
        ("LDAP",     "11:22", "11:32"),
        ("MSSQL",    "11:36", "11:45"),
        ("NetBIOS",  "11:50", "12:00"),
        ("SNMP",     "12:12", "12:23"),
        ("SSDP",     "12:27", "12:37"),
        ("UDP",      "12:45", "13:09"),
        ("UDP-Lag",  "13:11", "13:15"),
        ("WebDDoS",  "13:18", "13:29"),
        ("SYN",      "13:29", "13:34"),
        ("TFTP",     "13:35", "17:15"),
    ],
}

def build_windows_for_dates(mapping_dates, capture_tz_offset=-5):
    """
    mapping_dates: dict with keys "FIRST_DAY" and "SECOND_DAY" mapped to date string ("YYYY-MM-DD")
    capture_tz_offset: UTC offset hours of the original capture (CIC = -5 for EST)
    returns list of dicts: [{'attack':str,'start':epoch,'end':epoch,'day':...}, ...]
    """
    out = []
    for k, date_str in mapping_dates.items():
        if k not in CIC_WINDOWS:
            continue
        for attack, s,t in CIC_WINDOWS[k]:
            s_e, e_e = hhmm_to_epoch_range(date_str, s, t, capture_tz_offset=capture_tz_offset)
            out.append({"attack": attack, "start": s_e, "end": e_e, "day_label": k})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn_dir", required=True, help="folder with conn_*.log(.gz) files")
    ap.add_argument("--out", default="label_intervals.json", help="output json")
    ap.add_argument("--first_day_date", default="2018-03-11", help="date for FIRST_DAY windows (YYYY-MM-DD). Default 2018-03-11)")
    ap.add_argument("--second_day_date", default="2018-01-12", help="date for SECOND_DAY windows (YYYY-MM-DD). Default 2018-01-12)")
    ap.add_argument("--attacker_ips", nargs="*", default=["172.16.0.5"],
                    help="list of attacker source IPs to match (default includes common testbed IP 172.16.0.5).")
    ap.add_argument("--any-src-labels-window", action="store_true",
                    help="If set, label any flow in the time window as attack regardless of source IP (coarse).")
    ap.add_argument("--merge-gap", type=float, default=1.0, help="seconds: merge intervals separated by <= this gap")
    ap.add_argument("--capture-tz-offset", type=float, default=-5,
                    help="UTC offset of the capture timezone in hours. CIC-DDoS2019 = -5 (EST). Default: -5")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    conn_dir = Path(args.conn_dir)
    if not conn_dir.exists():
        raise SystemExit(f"conn_dir not found: {conn_dir}")

    # build schedule windows
    mapping_dates = {"FIRST_DAY": args.first_day_date, "SECOND_DAY": args.second_day_date}
    windows = build_windows_for_dates(mapping_dates, capture_tz_offset=args.capture_tz_offset)
    if args.verbose:
        print(f"[info] built {len(windows)} attack windows from schedule")

    # For faster checks let's build per-window attack sets; also normalize attacker ips set
    attacker_set = set(args.attacker_ips)

    # collect per-target intervals: key = (dst_ip, attack_label) -> list of (start,end)
    intervals_by_target = defaultdict(list)

    # find conn logs
    logs = sorted(list(conn_dir.glob("*.log")) + list(conn_dir.glob("*.log.gz")))
    if args.verbose:
        print(f"[info] found {len(logs)} conn logs under {conn_dir}")

    # For each log, iterate rows
    for log in logs:
        if args.verbose:
            print(f"[info] scanning {log.name}")
        try:
            for row in parse_zeek_conn_iter(log):
                # we need ts, id.orig_h, id.resp_h, duration
                try:
                    ts_s = float(row.get("ts", "") or "nan")
                except Exception:
                    continue
                if math.isnan(ts_s):
                    continue
                src = row.get("id.orig_h", "").strip()
                dst = row.get("id.resp_h", "").strip()
                if dst == "" or dst.lower() == "nan":
                    continue
                # duration may be present
                try:
                    dur = float(row.get("duration", "") or 0.0)
                except Exception:
                    dur = 0.0
                flow_end = ts_s + max(0.0, dur)
                # check every window (small count)
                for w in windows:
                    if ts_s >= w["start"] and ts_s <= w["end"]:
                        # within window
                        label_it = False
                        if args.any_src_labels_window:
                            label_it = True
                        else:
                            # require src in attacker_set
                            if src in attacker_set:
                                label_it = True
                        if label_it:
                            intervals_by_target[(dst, w["attack"])].append((ts_s, flow_end))
        except Exception as e:
            print(f"[warn] failed parsing {log}: {e}")

    # merge intervals per (dst,attack) and convert to list of dict entries
    out_entries = []
    for (dst, attack), ivs in intervals_by_target.items():
        merged = merge_intervals(ivs, merge_gap=args.merge_gap)
        for s,e in merged:
            out_entries.append({"target": dst, "start": float(s), "end": float(e), "tag": attack})

    # sort output for reproducibility
    out_entries = sorted(out_entries, key=lambda x: (str(x["target"]), x["start"], x["end"], x["tag"]))

    # write JSON
    with open(args.out, "wt") as fh:
        json.dump(out_entries, fh, indent=2)
    print(f"[done] wrote {len(out_entries)} intervals to {args.out}")
    if args.verbose:
        print("example entries:", out_entries[:5])

if __name__ == "__main__":
    main()
    