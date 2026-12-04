#!/usr/bin/env bash
# v6.3 TRZonal lot of 2026-12-04: six Int runs on the five-year grid with the Turkish zonal demand, prefix v63y5,
# all in scenarios_v63_trunk.csv (tools/build_v63_trunk.py).
#   test wave  Int_Base_TRZonal_v63_5y Int_BSSC_TRZonal_v63_5y Int_GECO_TRZonal_v63_5y
#   then       Int_OnlandTrunk_TRZonal_v63_5y Int_OnlandExit_TRZonal_v63_5y Int_FreeExpTR_TRZonal_v63_5y
#
#     setsid systemd-run --user --scope --unit=v63trz bash tools/run_v63_trunk.sh >> epm/output/v63_trzonal.log 2>&1 < /dev/null &
#     bash tools/run_v63_trunk.sh --list     print the plan and what is already there, run nothing
#
# For the server, with the conda environment of the model active. It runs next to other batches (the FreeExp lot of
# the same day): it starts the six runs one by one, in the order above, each time fewer than MAX_RUNS (default 3) EPM
# runs are alive on the server, all batches counted, and at least MIN_FREE_GB (default 20) of memory are available,
# seen twice 30 s apart. An Int five-year run takes about 22 GB, so three at a time is the ceiling. One call of
# tools/run_parallel.py per scenario (--jobs 1 --allow_running); logs and status.csv in
# epm/output/_parallel/v63trz_<date>.
#
# Zips. epm/output/v63_trzonal_test_<date>.zip holds the three scenario zips of the test wave, written as soon as
# its three runs have ended; epm/output/v63_trzonal_<date>.zip holds the six, at the end.
# Closing the SSH session that launched it can stop it: launch it through systemd-run as above and keep one SSH
# session open until the end (Linger is off on the server).
# Resumable: a scenario whose zip is complete is skipped by run_parallel.py, so the same command can be relaunched.
# To stop the lot: pkill -f run_v63_trunk.sh; pkill -f 'run_parallel.py --scenarios scenarios_v63_trunk'
# RUN_DATE (default 20261204) is the date of the labels; PYTHON (default python) is the interpreter.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261204}
PY=${PYTHON:-python}
MAXRUNS=${MAX_RUNS:-3}
MINFREE=${MIN_FREE_GB:-20}
PREFIX=v63y5
FOLDER=epm/input/data_blacksea
FILE=scenarios_v63_trunk.csv
WAVE1="Int_Base_TRZonal_v63_5y Int_BSSC_TRZonal_v63_5y Int_GECO_TRZonal_v63_5y"
WAVE2="Int_OnlandTrunk_TRZonal_v63_5y Int_OnlandExit_TRZonal_v63_5y Int_FreeExpTR_TRZonal_v63_5y"
WORK=epm/output/_parallel/v63trz_${DATE}
TESTZIP=epm/output/v63_trzonal_test_${DATE}.zip
LOTZIP=epm/output/v63_trzonal_${DATE}.zip

# Before anything runs: every column is in the scenario file.
if [ ! -f "$FOLDER/$FILE" ]; then
    echo "$FOLDER/$FILE missing (git pull, then dvc pull -r r2)"
    echo "STOPPED before any run"
    exit 2
fi
header=",$(head -n 1 "$FOLDER/$FILE" | tr -d '\r'),"
gap=0
for col in $WAVE1 $WAVE2; do
    case "$header" in
        *",$col,"*) ;;
        *) echo "column not in $FILE: $col"; gap=1 ;;
    esac
done
if [ "$gap" -ne 0 ]; then
    echo "STOPPED before any run (see the lines above)"
    exit 2
fi

if [ "${1:-}" = "--list" ]; then
    # shellcheck disable=SC2086
    "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --list -S $WAVE1 $WAVE2
    exit 0
fi

runs_alive() {  # EPM runs alive on the server, all batches, counted by their label
    ps -eo args= | grep '[e]pm\.py --folder_input' | sed -n 's/.*--simulation_label \([^ ]*\).*/\1/p' | sort -u | wc -l
}
free_gb() {
    awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo
}
slot_free() {
    [ "$(runs_alive)" -lt "$MAXRUNS" ] && [ "$(free_gb)" -ge "$MINFREE" ]
}
zip_of() {
    echo "epm/output/${PREFIX}_$1_${DATE}.zip"
}
make_zip() {  # $1 = zip to write, then the scenarios; says how many scenario zips it holds
    out=$1
    shift
    found=""
    have=0
    for c in "$@"; do
        z=$(zip_of "$c")
        if [ -f "$z" ]; then
            found="$found $z"
            have=$((have + 1))
        fi
    done
    if [ "$have" -gt 0 ]; then
        # shellcheck disable=SC2086
        "$PY" -m zipfile -c "$out" $found
    fi
    echo "$have"
}

PIDS1=""
PIDS=""
TEST_DONE=0
test_wave() {  # writes the test zip once the three launchers of the test wave have ended
    [ "$TEST_DONE" -eq 0 ] || return 0
    [ "$(echo $PIDS1 | wc -w)" -eq 3 ] || return 0
    for p in $PIDS1; do
        kill -0 "$p" 2>/dev/null && return 0
    done
    # shellcheck disable=SC2086
    n=$(make_zip "$TESTZIP" $WAVE1)
    echo "=== test wave ended, $(date '+%Y-%m-%d %H:%M:%S'): $n of 3 scenario zips, $TESTZIP"
    TEST_DONE=1
}

mkdir -p "$WORK"
echo "v6.3 TRZonal lot, 6 runs, labels ${PREFIX}_<scenario>_${DATE}, at most $MAXRUNS runs alive, $(date '+%Y-%m-%d %H:%M:%S')"
for col in $WAVE1 $WAVE2; do
    if ! slot_free; then
        echo "$(date '+%H:%M:%S') $col waits for a slot ($(runs_alive) runs alive, $(free_gb) GB free)"
    fi
    while true; do
        while ! slot_free; do
            test_wave
            sleep 30
        done
        sleep 30
        slot_free && break
    done
    echo "$(date '+%H:%M:%S') launch $col ($(runs_alive) runs alive, $(free_gb) GB free)"
    "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --allow_running \
        --work "$WORK" -S "$col" &
    pid=$!
    case " $WAVE1 " in
        *" $col "*) PIDS1="$PIDS1 $pid" ;;
    esac
    PIDS="$PIDS $pid"
    sleep 90  # the new run shows in ps before the next count
done

code=0
while true; do
    test_wave
    alive=0
    for p in $PIDS; do
        kill -0 "$p" 2>/dev/null && alive=1
    done
    [ "$alive" -eq 0 ] && break
    sleep 30
done
for p in $PIDS; do
    wait "$p" || code=1
done

# shellcheck disable=SC2086
have=$(make_zip "$LOTZIP" $WAVE1 $WAVE2)
echo ""
echo "=== end of the lot, $(date '+%Y-%m-%d %H:%M:%S'): $have of 6 scenario zips, launchers exit $code, $LOTZIP"
if [ "$have" -eq 6 ] && [ "$code" -eq 0 ]; then
    echo "lot complete"
    exit 0
fi
echo "lot incomplete: relaunch the same command, finished runs are skipped"
exit 1
