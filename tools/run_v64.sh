#!/usr/bin/env bash
# v6.4 of 2026-12-07: the 286 v6.3 runs again with the Turkish zonal demand, five-year grid, prefix v64y5, all in
# scenarios_v64.csv (tools/build_v64.py), in 32 lots of 7 to 10 runs, one zip per lot written as soon as its runs end:
#    1        int_centrals   Int central of FreeExp, FreeExpTR, Base, BSSC, GECO, Onland2R, AllCorridors, ArTur, TCasp,
#                            AllProjects
#    2        ext_centrals   Ext central of the nine cases (FreeExp, Base, BSSC, GECO, Onland2R, AllCorridors, ArTur,
#                            TCasp, AllProjects)
#    3        routes_combos  FreeExpAll, OnlandTR, OnlandGe, OnlandAz, OnlandAm, GECONoLeg, GECOArTur, Onland2RArTur,
#                            GECOTCasp, Onland2RTCasp
#    4 to 24  int_<sens>     one Int sensitivity each, the nine cases (eight for T24 and Fixed)
#   25 to 31  ext_<sens>     one Ext sensitivity each, the nine cases
#   32        rest           FreeExp Capex50/75/150, FreeExpTR WorldGasHigh and TRCapex50, TCasp KazPriceHigh/Low
# Lot zips: epm/output/v64_lot<NN>_<name>_<date>.zip. Progress: grep '=== lot' epm/output/v64.log
#
#     setsid systemd-run --user --scope --unit=v64 bash tools/run_v64.sh >> epm/output/v64.log 2>&1 < /dev/null &
#     bash tools/run_v64.sh --list     print the lots and what is already there, run nothing
#
# For the server, with the conda environment of the model active. It starts the runs one by one, lot after lot, each
# time fewer than MAX_RUNS (default 3) EPM runs are alive on the server, all batches counted, and at least MIN_FREE_GB
# (default 20) of memory are available, seen twice 30 s apart. An Int five-year run takes about 22 GB, so three at a
# time is the ceiling. One call of tools/run_parallel.py per scenario (--jobs 1 --allow_running); logs and status.csv
# in epm/output/_parallel/v64_<date>.
# Closing the last SSH session stops it unless Linger is on: launch it through systemd-run as above and keep one SSH
# session open until the end, or enable Linger first.
# Resumable: a scenario whose zip is complete is skipped by run_parallel.py, so the same command can be relaunched;
# a lot whose zip exists and whose runs were all there already is not zipped again.
# To stop the lot: pkill -f run_v64.sh; pkill -f 'run_parallel.py --scenarios scenarios_v64'
# RUN_DATE (default 20261207) is the date of the labels; PYTHON (default python) is the interpreter.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261207}
PY=${PYTHON:-python}
MAXRUNS=${MAX_RUNS:-3}
MINFREE=${MIN_FREE_GB:-20}
PREFIX=v64y5
FOLDER=epm/input/data_blacksea
FILE=scenarios_v64.csv
WORK=epm/output/_parallel/v64_${DATE}
TAG=v64_5y

CASES="FreeExp Base BSSC GECO Onland2R AllCorridors ArTur TCasp AllProjects"
INT_SENS="WorldGasHigh WorldGasLow CBAMBan T24 Fixed EU24NT EU26LEV EU26HEV EU24GA EU24DE NoNukeEU EUDataCentres
EUNuclearDelay EUREPlan NoCTN NoNukeAM ArmeniaGasV61 CaucasusGasNetback CaucasusRESigned GeorgiaPolicy RussiaOpen"
EXT_SENS="EUCBAM EU24NT EU24NTCBAM EU26LEV EU26HEV EU24GA EU24DE"
ROUTES="FreeExpAll OnlandTR OnlandGe OnlandAz OnlandAm GECONoLeg GECOArTur Onland2RArTur GECOTCasp Onland2RTCasp"
REST="FreeExp_Capex50 FreeExp_Capex75 FreeExp_Capex150 FreeExpTR_WorldGasHigh FreeExpTR_TRCapex50 TCasp_KazPriceHigh
TCasp_KazPriceLow"

LOT_NAME=()
LOT_COLS=()
add_lot() {  # $1 = lot name, then its scenarios
    LOT_NAME+=("$1")
    shift
    LOT_COLS+=("$*")
}
c=""; for k in FreeExp FreeExpTR $CASES; do
    case " $c " in *" Int_${k}_${TAG} "*) ;; *) c="$c Int_${k}_${TAG}" ;; esac
done; add_lot int_centrals $c
c=""; for k in $CASES; do c="$c Ext_${k}_${TAG}"; done; add_lot ext_centrals $c
c=""; for k in $ROUTES; do c="$c Int_${k}_${TAG}"; done; add_lot routes_combos $c
for s in $INT_SENS; do
    c=""
    for k in $CASES; do
        case "$k $s" in "Onland2R T24"|"Onland2R Fixed") continue ;; esac  # no such v6.3 column
        c="$c Int_${k}_${s}_${TAG}"
    done
    add_lot "int_$(echo "$s" | tr 'A-Z' 'a-z')" $c
done
for s in $EXT_SENS; do
    c=""; for k in $CASES; do c="$c Ext_${k}_${s}_${TAG}"; done
    add_lot "ext_$(echo "$s" | tr 'A-Z' 'a-z')" $c
done
c=""; for k in $REST; do c="$c Int_${k}_${TAG}"; done; add_lot rest $c
NLOT=${#LOT_NAME[@]}
ALL="${LOT_COLS[*]}"
NALL=$(echo $ALL | wc -w)

lot_zip() {  # $1 = lot index from 0
    printf "epm/output/v64_lot%02d_%s_%s.zip" $(($1 + 1)) "${LOT_NAME[$1]}" "$DATE"
}
zip_of() {
    echo "epm/output/${PREFIX}_$1_${DATE}.zip"
}
zip_complete() {  # $1 = scenario; its zip holds <scenario>/epmresults.gdx, the test of run_parallel.py
    "$PY" -c "import sys; sys.path.insert(0, 'tools'); import run_sequential as rs; from pathlib import Path; \
sys.exit(0 if rs.zip_ok(Path(sys.argv[1]), sys.argv[2]) else 1)" "$(zip_of "$1")" "$1" 2>/dev/null
}

# Before anything runs: the lots against the scenario file, every column in exactly one lot.
if [ "$NLOT" -ne 32 ] || [ "$NALL" -ne 286 ]; then
    echo "$NLOT lots and $NALL scenarios, expected 32 and 286"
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
    for i in $(seq 0 $((NLOT - 1))); do
        have=0
        n=0
        for col in ${LOT_COLS[$i]}; do
            n=$((n + 1))
            [ -f "$(zip_of "$col")" ] && have=$((have + 1))
        done
        z=$(lot_zip "$i")
        printf "lot %2d %-24s %2d runs, %2d scenario zips there%s\n" $((i + 1)) "${LOT_NAME[$i]}" "$n" "$have" \
            "$([ -f "$z" ] && echo ", lot zip there")"
    done
    echo "$NLOT lots, $NALL scenarios, labels ${PREFIX}_<scenario>_${DATE}"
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
        "$PY" -m zipfile -c "$out.part" $found && mv -f "$out.part" "$out"
    fi
    echo "$have"
}

LOT_PIDS=()
LOT_SEEN=()
LOT_RAN=()
LOT_DONE=()
for i in $(seq 0 $((NLOT - 1))); do
    LOT_PIDS[$i]=""
    LOT_SEEN[$i]=0
    LOT_RAN[$i]=0
    LOT_DONE[$i]=0
done
lot_check() {  # writes the zip of each lot once all its scenarios have been handed out and their launchers ended
    for i in $(seq 0 $((NLOT - 1))); do
        [ "${LOT_DONE[$i]}" -eq 0 ] || continue
        [ "${LOT_SEEN[$i]}" -eq "$(echo ${LOT_COLS[$i]} | wc -w)" ] || continue
        alive=0
        for p in ${LOT_PIDS[$i]}; do
            kill -0 "$p" 2>/dev/null && alive=1
        done
        [ "$alive" -eq 0 ] || continue
        z=$(lot_zip "$i")
        size=$(echo ${LOT_COLS[$i]} | wc -w)
        if [ "${LOT_RAN[$i]}" -eq 0 ] && [ -f "$z" ]; then
            echo "=== lot $((i + 1)) ${LOT_NAME[$i]} already zipped: $z"
        else
            # shellcheck disable=SC2086
            n=$(make_zip "$z" ${LOT_COLS[$i]})
            echo "=== lot $((i + 1)) ${LOT_NAME[$i]} ended, $(date '+%Y-%m-%d %H:%M:%S'): $n of $size scenario zips, $z"
        fi
        LOT_DONE[$i]=1
    done
}

mkdir -p "$WORK"
echo "v6.4, $NALL runs in $NLOT lots, labels ${PREFIX}_<scenario>_${DATE}, at most $MAXRUNS runs alive, $(date '+%Y-%m-%d %H:%M:%S')"
k=0
for i in $(seq 0 $((NLOT - 1))); do
    echo "$(date '+%H:%M:%S') lot $((i + 1)) of $NLOT: ${LOT_NAME[$i]}"
    for col in ${LOT_COLS[$i]}; do
        k=$((k + 1))
        LOT_SEEN[$i]=$((LOT_SEEN[$i] + 1))
        if zip_complete "$col"; then
            echo "$(date '+%H:%M:%S') skip $k of $NALL: $col (zip there)"
            lot_check
            continue
        fi
        if ! slot_free; then
            echo "$(date '+%H:%M:%S') $col waits for a slot ($(runs_alive) runs alive, $(free_gb) GB free)"
        fi
        while true; do
            while ! slot_free; do
                lot_check
                sleep 30
            done
            sleep 30
            slot_free && break
        done
        echo "$(date '+%H:%M:%S') launch $k of $NALL: $col ($(runs_alive) runs alive, $(free_gb) GB free)"
        "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --allow_running \
            --work "$WORK" -S "$col" &
        LOT_PIDS[$i]="${LOT_PIDS[$i]} $!"
        LOT_RAN[$i]=1
        sleep 90  # the new run shows in ps before the next count
        lot_check
    done
done

code=0
while true; do
    lot_check
    alive=0
    for i in $(seq 0 $((NLOT - 1))); do
        for p in ${LOT_PIDS[$i]}; do
            kill -0 "$p" 2>/dev/null && alive=1
        done
    done
    [ "$alive" -eq 0 ] && break
    sleep 30
done
lot_check
for i in $(seq 0 $((NLOT - 1))); do
    for p in ${LOT_PIDS[$i]}; do
        wait "$p" || code=1
    done
done

have=0
for col in $ALL; do
    [ -f "$(zip_of "$col")" ] && have=$((have + 1))
done
echo ""
echo "=== end of v6.4, $(date '+%Y-%m-%d %H:%M:%S'): $have of $NALL scenario zips, launchers exit $code"
if [ "$have" -eq "$NALL" ] && [ "$code" -eq 0 ]; then
    echo "v6.4 complete"
    exit 0
fi
echo "v6.4 incomplete: relaunch the same command, finished runs are skipped"
exit 1
