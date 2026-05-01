#!/bin/bash
# mawi_process_local.sh
# Requires: zeek, aria2c, tcpdump in PATH (WSL)
#
# Smart logic:
#   - log.gz exists in WIN_OUT_DIR  → skip entirely
#   - .pcap.gz exists in WIN_DATA   → skip download, copy to WSL first
#   - All heavy I/O (decompress, split, Zeek) happens inside WSL filesystem for speed

# ── Paths ─────────────────────────────────────────────────────────
WIN_DATA="/mnt/c/Users/Soham/Desktop/DDOS/data"
WIN_OUT_DIR="/mnt/c/Users/Soham/Desktop/DDOS/data/mawi_logs"
WSL_WORK="$HOME/mawi_work"
WSL_LOGS="$WSL_WORK/logs"

BASE_URL="http://mawi.nezu.wide.ad.jp/mawi/samplepoint-F/2026/"
WORKERS=$(nproc)
CHUNK_MB=2000

mkdir -p "$WIN_OUT_DIR" "$WSL_WORK" "$WSL_LOGS"

for DAY in 01 02 03 04 05 06; do
    FILENAME="202603${DAY}1400.pcap.gz"
    URL="${BASE_URL}${FILENAME}"
    WIN_GZ="${WIN_DATA}/${FILENAME}"
    WSL_GZ="${WSL_WORK}/${FILENAME}"
    WSL_RAW="${WSL_WORK}/${FILENAME%.gz}"
    LOG_NAME="mawi_202603${DAY}1400.log.gz"
    WIN_LOG="${WIN_OUT_DIR}/${LOG_NAME}"
    WSL_LOG="${WSL_LOGS}/${LOG_NAME}"
    CHUNK_PREFIX="${WSL_WORK}/chunk_${DAY}_"

    echo ""
    echo "══════════════════════════════════════════"
    echo "Day $DAY: $FILENAME"
    echo "══════════════════════════════════════════"

    # ── Skip if final log already exists ──────────────────────────
    if [ -s "$WIN_LOG" ] || [ -s "$WSL_LOG" ]; then
        echo "  SKIP — log already done"
        continue
    fi

    # ── Get .pcap.gz into WSL workspace ───────────────────────────
    if [ -s "$WSL_GZ" ]; then
        echo "  .pcap.gz already in WSL workspace"
    elif [ -s "$WIN_GZ" ]; then
        WIN_MB=$(du -m "$WIN_GZ" | cut -f1)
        echo "  Found on Windows (${WIN_MB} MB) — copying to WSL filesystem for fast I/O..."
        cp "$WIN_GZ" "$WSL_GZ"
        echo "  Copy done"
    else
        echo "  Downloading → WSL workspace..."
        aria2c -x 16 -s 8 -k 1M \
            --user-agent="Mozilla/5.0" \
            --console-log-level=error \
            -d "$WSL_WORK" -o "$FILENAME" "$URL"
        if [ ! -s "$WSL_GZ" ]; then
            echo "  FAILED — download"
            continue
        fi
        echo "  Downloaded: $(du -m "$WSL_GZ" | cut -f1) MB"
    fi

    # ── Decompress inside WSL ──────────────────────────────────────
    echo "  Decompressing inside WSL..."
    gunzip -k -f "$WSL_GZ"
    if [ ! -s "$WSL_RAW" ]; then
        echo "  FAILED — gunzip"
        continue
    fi
    # rm "$WSL_GZ"
    echo "  Decompressed: $(du -m "$WSL_RAW" | cut -f1) MB"

    # ── Split with tcpdump ────────────────────────────────────────
    echo "  Splitting into ${CHUNK_MB}MB chunks for $WORKERS workers..."
    tcpdump -r "$WSL_RAW" -w "${CHUNK_PREFIX}" -C ${CHUNK_MB} 2>/dev/null
    rm "$WSL_RAW"

    # tcpdump names: prefix (first file), prefix1, prefix2 ...
    CHUNKS=()
    [ -s "${CHUNK_PREFIX}" ] && CHUNKS+=("${CHUNK_PREFIX}")
    for f in "${CHUNK_PREFIX}"[0-9]*; do
        [ -s "$f" ] && CHUNKS+=("$f")
    done

    if [ ${#CHUNKS[@]} -eq 0 ]; then
        echo "  FAILED — tcpdump split produced no chunks"
        echo "  Check tcpdump is installed: which tcpdump"
        continue
    fi
    echo "  ${#CHUNKS[@]} chunk(s) — running Zeek in parallel..."

    # ── Parallel Zeek ─────────────────────────────────────────────
    printf '%s\n' "${CHUNKS[@]}" | xargs -P "$WORKERS" -I{} bash -c '
        CHUNK="{}"
        CHUNK_OUT="${CHUNK}_out"
        mkdir -p "$CHUNK_OUT"
        zeek -C -b -r "$CHUNK" base/protocols/conn \
            Log::default_logdir="$CHUNK_OUT" 2>/dev/null
        echo "    chunk done: $(basename $CHUNK)"
    '

    # ── Merge conn.logs ───────────────────────────────────────────
    echo "  Merging..."
    MERGED="${WSL_WORK}/merged_${DAY}.log"
    HEADER_WRITTEN=0

    for CHUNK in "${CHUNKS[@]}"; do
        CLOG="${CHUNK}_out/conn.log"
        [ ! -s "$CLOG" ] && continue
        if [ $HEADER_WRITTEN -eq 0 ]; then
            cat "$CLOG" > "$MERGED"
            HEADER_WRITTEN=1
        else
            grep -v '^#' "$CLOG" >> "$MERGED"
        fi
    done

    if [ ! -s "$MERGED" ]; then
        echo "  FAILED — Zeek produced no conn.log"
        rm -f "${CHUNK_PREFIX}" "${CHUNK_PREFIX}"[0-9]*
        rm -rf "${CHUNK_PREFIX}"*_out
        continue
    fi

    FLOWS=$(grep -vc '^#' "$MERGED" 2>/dev/null || echo "?")
    echo "  Flows: $FLOWS"

    # ── Compress (only needed columns) ────────────────────────────
    echo "  Compressing → $LOG_NAME"
    zeek-cut ts uid id.orig_h id.orig_p id.resp_h id.resp_p proto \
        duration orig_bytes resp_bytes conn_state \
        orig_pkts resp_pkts orig_ip_bytes resp_ip_bytes \
        < "$MERGED" | gzip -1 > "$WSL_LOG"

    if [ ! -s "$WSL_LOG" ]; then
        echo "  FAILED — compression produced empty file"
        continue
    fi

    # ── Copy final log to Windows output ──────────────────────────
    echo "  Copying log to Windows..."
    cp "$WSL_LOG" "$WIN_LOG"

    # ── Cleanup ───────────────────────────────────────────────────
    rm -f "$MERGED" "$WSL_LOG"
    rm -f "${CHUNK_PREFIX}" "${CHUNK_PREFIX}"[0-9]*
    rm -rf "${CHUNK_PREFIX}"*_out

    echo "  Done → $LOG_NAME ($(du -m "$WIN_LOG" | cut -f1) MB)"
done

echo ""
echo "══════════════════════════════════════════"
echo "All done. Logs in: $WIN_OUT_DIR"
ls -lh "$WIN_OUT_DIR" 2>/dev/null
echo "══════════════════════════════════════════"