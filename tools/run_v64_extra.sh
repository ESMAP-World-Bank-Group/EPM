#!/usr/bin/env bash
# v6.4 complement of 2026-12-08: nine Int runs in scenarios_v64_extra.csv (tools/build_v64_extra.py), five-year grid,
# prefix v64y5, Turkish zonal demand as every v6.4 run:
#    Int_FreeExpCables, _WorldGasHigh, _EU24NT, _EU26HEV   BSSC and GEC open to 4 cables each (cable count test)
#    Int_Onland2R_T24, Int_Onland2R_Fixed                 the overland corridor under the two border variants
#    Int_AraZ, Int_ThraceGreece, Int_BSSCOnland2R         Armenia to Azerbaijan alone, Thrace to Greece alone,
#                                                         the BSSC with the overland corridor and no GEC
# One zip at the end: epm/output/v64_extra_<date>.zip, written as .part then renamed.
#
#     setsid systemd-run --user --scope --unit=v64x bash tools/run_v64_extra.sh >> epm/output/v64_extra.log 2>&1 < /dev/null &
#     bash tools/run_v64_extra.sh --list     print the runs and what is already there, run nothing
#
# For the server, with the conda environment of the model active. It starts the runs one by one, free expansion first
# (the longest), each time fewer than MAX_RUNS (default 3) EPM runs are alive on the server, all batches counted, and
# at least MIN_FREE_GB (default 20) of memory are available, seen twice 30 s apart. One call of tools/run_parallel.py
# per scenario (--jobs 1 --allow_running); logs and status.csv in epm/output/_parallel/v64x_<date>.
# Resumable: a scenario whose zip holds its epmresults.gdx is skipped, so the same command can be relaunched.
# To stop: pkill -f run_v64_extra.sh; pkill -f 'run_parallel.py --scenarios scenarios_v64_extra'
# RUN_DATE (default 20261208) is the date of the labels; PYTHON (default python) is the interpreter; LAUNCH_PAUSE_S
# (default 90) and POLL_S (default 30) are the two waits, shortened only for a dry test.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261208}
PY=${PYTHON:-python}
MAXRUNS=${MAX_RUNS:-3}
MINFREE=${MIN_FREE_GB:-20}
PAUSE=${LAUNCH_PAUSE_S:-90}  # after a launch, so the new run shows in ps before the next count
POLL=${POLL_S:-30}  # between two looks at the slots
PREFIX=v64y5
FOLDER=epm/input/data_blacksea
FILE=scenarios_v64_extra.csv
WORK=epm/output/_parallel/v64x_${DATE}
GROUP_ZIP=epm/output/v64_extra_${DATE}.zip
COLS="Int_FreeExpCables_v64_5y Int_FreeExpCables_WorldGasHigh_v64_5y Int_FreeExpCables_EU24NT_v64_5y
Int_FreeExpCables_EU26HEV_v64_5y Int_Onland2R_T24_v64_5y Int_Onland2R_Fixed_v64_5y Int_AraZ_v64_5y
Int_ThraceGreece_v64_5y Int_BSSCOnland2R_v64_5y"
NALL=$(echo $COLS | wc -w)

zip_of() {  # $1 = scenario
    echo "epm/output/${PREFIX}_$1_${DATE}.zip"
}
zip_complete() {  # $1 = scenario; its zip holds <scenario>/epmresults.gdx, the test of run_parallel.py
    "$PY" -c "import sys; sys.path.insert(0, 'tools'); import run_sequential as rs; from pathlib import Path; \
sys.exit(0 if rs.zip_ok(Path(sys.argv[1]), sys.argv[2]) else 1)" "$(zip_of "$1")" "$1" 2>/dev/null
}
runs_alive() {  # EPM runs alive on the server, all batches, counted by their label
    ps -eo args= | grep '[e]pm\.py --folder_input' | sed -n 's/.*--simulation_label \([^ ]*\).*/\1/p' | sort -u | wc -l
}
free_gb() {  # MemAvailable, or MemFree where the kernel does not give it
    awk '/^MemAvailable:/ {a = $2} /^MemFree:/ {f = $2} END {printf "%d", (a != "" ? a : f) / 1048576}' /proc/meminfo
}
slot_free() {
    [ "$(runs_alive)" -lt "$MAXRUNS" ] && [ "$(free_gb)" -ge "$MINFREE" ]
}

# Before anything runs: the run list against the scenario file
if [ "$NALL" -ne 9 ]; then
    echo "$NALL scenarios in the list, expected 9"
    echo "STOPPED before any run"
    exit 2
fi
if [ ! -f "$FOLDER/$FILE" ]; then
    echo "$FOLDER/$FILE missing (git pull, then dvc pull -r r2)"
    echo "STOPPED before any run"
    exit 2
fi
header=$(head -n 1 "$FOLDER/$FILE" | tr -d '\r' | tr ',' '\n' | tail -n +2 | sort)
listed=$(echo $COLS | tr ' ' '\n' | sort)
if [ "$header" != "$listed" ]; then
    echo "the run list and the columns of $FILE differ:"
    diff <(echo "$header") <(echo "$listed") | grep '^[<>]' | sed 's/^</  only in the file:/; s/^>/  only in the list:/'
    echo "STOPPED before any run"
    exit 2
fi

if [ "${1:-}" = "--list" ]; then
    n_have=0
    for col in $COLS; do
        if zip_complete "$col"; then
            n_have=$((n_have + 1))
            echo "  done     $col"
        else
            echo "  to run   $col"
        fi
    done
    echo "$n_have of $NALL scenario zips complete$([ -f "$GROUP_ZIP" ] && echo ", group zip there: $GROUP_ZIP")"
    exit 0
fi

mkdir -p "$WORK"
echo "v6.4 extra, $NALL runs, labels ${PREFIX}_<scenario>_${DATE}, at most $MAXRUNS runs alive, $(date '+%Y-%m-%d %H:%M:%S')"
pids=""
k=0
for col in $COLS; do
    k=$((k + 1))
    if zip_complete "$col"; then
        echo "$(date '+%H:%M:%S') skip $k of $NALL: $col (zip there)"
        continue
    fi
    if ! slot_free; then
        echo "$(date '+%H:%M:%S') $col waits for a slot ($(runs_alive) runs alive, $(free_gb) GB free)"
    fi
    while true; do
        while ! slot_free; do
            sleep "$POLL"
        done
        sleep "$POLL"
        slot_free && break
    done
    echo "$(date '+%H:%M:%S') launch $k of $NALL: $col ($(runs_alive) runs alive, $(free_gb) GB free)"
    "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --allow_running \
        --work "$WORK" -S "$col" &
    pids="$pids $!"
    sleep "$PAUSE"
done

code=0
for p in $pids; do
    wait "$p" || code=1
done

found=""
n_have=0
for col in $COLS; do
    if zip_complete "$col"; then
        found="$found $(zip_of "$col")"
        n_have=$((n_have + 1))
    else
        echo "  missing or incomplete: $col"
    fi
done
if [ "$n_have" -gt 0 ]; then
    # shellcheck disable=SC2086
    "$PY" -m zipfile -c "$GROUP_ZIP.part" $found && mv -f "$GROUP_ZIP.part" "$GROUP_ZIP"
fi
echo ""
echo "=== end of v6.4 extra, $(date '+%Y-%m-%d %H:%M:%S'): $n_have of $NALL scenario zips in $GROUP_ZIP, launchers exit $code"
if [ "$n_have" -eq "$NALL" ] && [ "$code" -eq 0 ]; then
    echo "v6.4 extra complete"
    exit 0
fi
echo "v6.4 extra incomplete: relaunch the same command, finished runs are skipped"
exit 1
