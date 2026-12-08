#!/usr/bin/env bash
# v6.5 of 2026-12-08: the 301 v6.4 runs again with the real Armenian hourly demand shape, five-year grid, prefix
# v65y5, all in scenarios_v65.csv (tools/build_v65.py). The lots come from tools/build_v65.py --lots, 35 lots of 1 to
# 10 runs, the test Int Base first, Int before Ext; one zip per lot, written as soon as its runs end:
#    epm/output/v65_lot<NN>_<name>_<date>.zip      progress: grep '=== lot' epm/output/v65.log
#
#     setsid systemd-run --user --scope --unit=v65 bash tools/run_v65.sh >> epm/output/v65.log 2>&1 < /dev/null &
#     bash tools/run_v65.sh --list         print the lots and what is already there, run nothing
#     bash tools/run_v65.sh 1 2 3          run these lots only (numbers as in --list)
#
# For the server, with the conda environment of the model active. It starts the runs one by one, lot after lot, each
# time fewer than MAX_RUNS (default 3) EPM runs are alive on the server, all batches counted, at least MIN_FREE_GB
# (default 20) of memory are available and at least MIN_DISK_GB (default 5) are free on the output disk, seen twice
# POLL_S apart. One call of tools/run_parallel.py per scenario (--jobs 1 --allow_running); logs and status.csv in
# epm/output/_parallel/v65_<date>.
# Resumable: a scenario whose zip holds its epmresults.gdx is skipped, so the same command can be relaunched; a lot is
# zipped again when its last run ends.
# To stop: pkill -f run_v65.sh; pkill -f 'run_parallel.py --scenarios scenarios_v65'
# RUN_DATE (default 20261208) is the date of the labels; PYTHON (default python) is the interpreter; LAUNCH_PAUSE_S
# (default 90) and POLL_S (default 30) are the two waits, shortened only for a dry test.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261208}
PY=${PYTHON:-python}
MAXRUNS=${MAX_RUNS:-3}
MINFREE=${MIN_FREE_GB:-20}
MINDISK=${MIN_DISK_GB:-5}
PAUSE=${LAUNCH_PAUSE_S:-90}
POLL=${POLL_S:-30}
PREFIX=v65y5
FOLDER=epm/input/data_blacksea
FILE=scenarios_v65.csv
WORK=epm/output/_parallel/v65_${DATE}

LOT_NAME=()
LOT_COLS=()
while IFS='|' read -r lot_name lot_cols; do
    lot_cols=${lot_cols%$'\r'}  # Python on Windows ends its lines with CR LF
    LOT_NAME+=("$lot_name")
    LOT_COLS+=("$lot_cols")
done < <("$PY" tools/build_v65.py --lots)
NLOT=${#LOT_NAME[@]}
ALL="${LOT_COLS[*]}"
NALL=$(echo $ALL | wc -w)

lot_zip() {  # $1 = lot index from 0
    printf "epm/output/v65_lot%02d_%s_%s.zip" $(($1 + 1)) "${LOT_NAME[$1]}" "$DATE"
}
zip_of() {  # $1 = scenario
    echo "epm/output/${PREFIX}_$1_${DATE}.zip"
}
zip_complete() {  # $1 = scenario; its zip holds <scenario>/epmresults.gdx, the test of run_parallel.py
    "$PY" -c "import sys; sys.path.insert(0, 'tools'); import run_sequential as rs; from pathlib import Path; \
sys.exit(0 if rs.zip_ok(Path(sys.argv[1]), sys.argv[2]) else 1)" "$(zip_of "$1")" "$1" 2>/dev/null
}
runs_alive() {  # EPM runs alive on the server, all batches, counted by their label
    ps -eo args= 2>/dev/null | grep '[e]pm\.py --folder_input' | sed -n 's/.*--simulation_label \([^ ]*\).*/\1/p' \
        | sort -u | wc -l
}
free_gb() {  # MemAvailable, or MemFree where the kernel does not give it
    awk '/^MemAvailable:/ {a = $2} /^MemFree:/ {f = $2} END {printf "%d", (a != "" ? a : f) / 1048576}' /proc/meminfo
}
disk_gb() {
    df -Pk epm/output | awk 'NR == 2 {printf "%d", $4 / 1048576}'
}
slot_free() {
    [ "$(runs_alive)" -lt "$MAXRUNS" ] && [ "$(free_gb)" -ge "$MINFREE" ] && [ "$(disk_gb)" -ge "$MINDISK" ]
}
make_zip() {  # $1 = zip to write, then the scenarios; prints how many complete scenario zips it holds
    local out=$1 found="" have=0 c
    shift
    for c in "$@"; do
        if zip_complete "$c"; then
            found="$found $(zip_of "$c")"
            have=$((have + 1))
        fi
    done
    if [ "$have" -gt 0 ]; then
        # shellcheck disable=SC2086
        "$PY" -m zipfile -c "$out.part" $found && mv -f "$out.part" "$out"
    fi
    echo "$have"
}

# Before anything runs: the lots against the scenario file, every column in exactly one lot
if [ "$NLOT" -ne 35 ] || [ "$NALL" -ne 301 ]; then
    echo "$NLOT lots and $NALL scenarios from tools/build_v65.py --lots, expected 35 and 301"
    echo "STOPPED before any run"
    exit 2
fi
if [ ! -f "$FOLDER/$FILE" ]; then
    echo "$FOLDER/$FILE missing (git pull, then dvc pull -r r2)"
    echo "STOPPED before any run"
    exit 2
fi
twice=$(echo $ALL | tr ' ' '\n' | sort | uniq -d)
if [ -n "$twice" ]; then
    echo "scenarios in two lots: $twice"
    echo "STOPPED before any run"
    exit 2
fi
header=$(head -n 1 "$FOLDER/$FILE" | tr -d '\r' | tr ',' '\n' | tail -n +2 | sort)
lotted=$(echo $ALL | tr ' ' '\n' | sort)
if [ "$header" != "$lotted" ]; then
    echo "the lots and the columns of $FILE differ:"
    diff <(echo "$header") <(echo "$lotted") | grep '^[<>]' | sed 's/^</  only in the file:/; s/^>/  only in the lots:/'
    echo "STOPPED before any run"
    exit 2
fi

if [ "${1:-}" = "--list" ]; then
    for ((li = 0; li < NLOT; li++)); do
        have=0
        n=0
        for col in ${LOT_COLS[li]}; do
            n=$((n + 1))
            [ -f "$(zip_of "$col")" ] && have=$((have + 1))
        done
        z=$(lot_zip "$li")
        printf "lot %2d %-24s %2d runs, %2d scenario zips there%s\n" $((li + 1)) "${LOT_NAME[li]}" "$n" "$have" \
            "$([ -f "$z" ] && echo ", lot zip there")"
    done
    echo "$NLOT lots, $NALL scenarios, labels ${PREFIX}_<scenario>_${DATE}"
    exit 0
fi

# lots to run: the numbers given, or all
SELECTED=""
if [ "$#" -gt 0 ]; then
    for a in "$@"; do
        case "$a" in
            ''|*[!0-9]*) echo "not a lot number: $a"; echo "STOPPED before any run"; exit 2 ;;
        esac
        if [ "$a" -lt 1 ] || [ "$a" -gt "$NLOT" ]; then
            echo "no lot $a (1 to $NLOT)"
            echo "STOPPED before any run"
            exit 2
        fi
        SELECTED="$SELECTED $((a - 1))"
    done
else
    for ((li = 0; li < NLOT; li++)); do SELECTED="$SELECTED $li"; done
fi

LOT_PIDS=()
LOT_LEFT=()
LOT_DONE=()
for ((li = 0; li < NLOT; li++)); do
    LOT_PIDS[li]=""
    LOT_LEFT[li]=$(echo ${LOT_COLS[li]} | wc -w)
    LOT_DONE[li]=1
done
for li in $SELECTED; do LOT_DONE[li]=0; done

lot_check() {  # zips each selected lot once all its scenarios are handed out and their launchers have ended
    local j p alive z n size
    for ((j = 0; j < NLOT; j++)); do
        [ "${LOT_DONE[j]}" -eq 0 ] || continue
        [ "${LOT_LEFT[j]}" -eq 0 ] || continue
        alive=0
        for p in ${LOT_PIDS[j]}; do
            kill -0 "$p" 2>/dev/null && alive=1
        done
        [ "$alive" -eq 0 ] || continue
        z=$(lot_zip "$j")
        size=$(echo ${LOT_COLS[j]} | wc -w)
        # shellcheck disable=SC2086
        n=$(make_zip "$z" ${LOT_COLS[j]})
        echo "=== lot $((j + 1)) ${LOT_NAME[j]} ended, $(date '+%Y-%m-%d %H:%M:%S'): $n of $size scenario zips, $z"
        LOT_DONE[j]=1
    done
}

mkdir -p "$WORK"
echo "v6.5, lots$(for li in $SELECTED; do printf ' %d' $((li + 1)); done) of $NLOT, labels ${PREFIX}_<scenario>_${DATE}," \
    "at most $MAXRUNS runs alive, $(date '+%Y-%m-%d %H:%M:%S')"
k=0
for li in $SELECTED; do
    echo "$(date '+%H:%M:%S') lot $((li + 1)) of $NLOT: ${LOT_NAME[li]}"
    for col in ${LOT_COLS[li]}; do
        k=$((k + 1))
        if zip_complete "$col"; then
            echo "$(date '+%H:%M:%S') skip $col (zip there)"
            LOT_LEFT[li]=$((LOT_LEFT[li] - 1))
            lot_check
            continue
        fi
        if ! slot_free; then
            echo "$(date '+%H:%M:%S') $col waits for a slot ($(runs_alive) runs alive, $(free_gb) GB free, $(disk_gb) GB disk)"
        fi
        while true; do
            while ! slot_free; do
                lot_check
                sleep "$POLL"
            done
            sleep "$POLL"
            slot_free && break
        done
        echo "$(date '+%H:%M:%S') launch $k: $col ($(runs_alive) runs alive, $(free_gb) GB free, $(disk_gb) GB disk)"
        "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --allow_running \
            --work "$WORK" -S "$col" &
        LOT_PIDS[li]="${LOT_PIDS[li]} $!"
        LOT_LEFT[li]=$((LOT_LEFT[li] - 1))
        sleep "$PAUSE"
        lot_check
    done
done

code=0
while true; do
    lot_check
    alive=0
    for li in $SELECTED; do
        for p in ${LOT_PIDS[li]}; do
            kill -0 "$p" 2>/dev/null && alive=1
        done
    done
    [ "$alive" -eq 0 ] && break
    sleep "$POLL"
done
lot_check
for li in $SELECTED; do
    for p in ${LOT_PIDS[li]}; do
        wait "$p" || code=1
    done
done

have=0
want=0
for li in $SELECTED; do
    for col in ${LOT_COLS[li]}; do
        want=$((want + 1))
        if zip_complete "$col"; then
            have=$((have + 1))
        else
            echo "  missing or incomplete: $col"
        fi
    done
done
echo ""
echo "=== end of v6.5, $(date '+%Y-%m-%d %H:%M:%S'): $have of $want scenario zips, launchers exit $code"
if [ "$have" -eq "$want" ] && [ "$code" -eq 0 ]; then
    echo "v6.5 complete"
    exit 0
fi
echo "v6.5 incomplete: relaunch the same command, finished runs are skipped"
exit 1
