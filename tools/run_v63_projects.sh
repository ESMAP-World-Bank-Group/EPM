#!/usr/bin/env bash
# v6.3 project lot of 2026-12-04: 71 runs on the five-year grid, prefix v63y5, all in scenarios_v63_projects.csv
# (tools/build_v63_projects.py), in three groups, one zip each:
#   G1   9 runs  FreeExpAll, FreeExpTR_TRCapex50, AllProjects Int and Ext, OnlandTR, OnlandGe, OnlandAz, OnlandAm,
#                GECONoLeg                                       epm/output/v63_routes_allprojects_<date>.zip
#   G2  34 runs  TCasp: central, tornado, Onland2R and GECO plus TCasp, Kazakh prices high and low
#                                                                epm/output/v63_tcasp_<date>.zip
#   G3  28 runs  AllProjects tornado                             epm/output/v63_allprojects_tornado_<date>.zip
#
#     setsid systemd-run --user --scope --unit=v63prj bash tools/run_v63_projects.sh >> epm/output/v63_projects.log 2>&1 < /dev/null &
#     bash tools/run_v63_projects.sh --list     print the plan and what is already there, run nothing
#
# For the server, with the conda environment of the model active. It starts the runs one by one, in the order above,
# each time fewer than MAX_RUNS (default 3) EPM runs are alive on the server, all batches counted, and at least
# MIN_FREE_GB (default 20) of memory are available, seen twice 30 s apart. An Int five-year run takes about 22 GB, so
# three at a time is the ceiling. One call of tools/run_parallel.py per scenario (--jobs 1 --allow_running); logs and
# status.csv in epm/output/_parallel/v63prj_<date>.
# A group zip is written as soon as the runs of its group have ended.
# Closing the last SSH session stops it (Linger is off on the server): launch it through systemd-run as above and keep
# one SSH session open until the end.
# Resumable: a scenario whose zip is complete is skipped by run_parallel.py, so the same command can be relaunched.
# To stop the lot: pkill -f run_v63_projects.sh; pkill -f 'run_parallel.py --scenarios scenarios_v63_projects'
# RUN_DATE (default 20261204) is the date of the labels; PYTHON (default python) is the interpreter.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261204}
PY=${PYTHON:-python}
MAXRUNS=${MAX_RUNS:-3}
MINFREE=${MIN_FREE_GB:-20}
PREFIX=v63y5
FOLDER=epm/input/data_blacksea
FILE=scenarios_v63_projects.csv
WORK=epm/output/_parallel/v63prj_${DATE}

INT_SENS="NoCTN NoNukeAM ArmeniaGasV61 CaucasusGasNetback CaucasusRESigned GeorgiaPolicy RussiaOpen WorldGasHigh
WorldGasLow T24 Fixed EU24NT EU26LEV EU26HEV EU24GA EU24DE CBAMBan NoNukeEU EUDataCentres EUNuclearDelay EUREPlan"
EXT_SENS="EUCBAM EU24NT EU26LEV EU26HEV EU24GA EU24DE EU24NTCBAM"

G1="Int_FreeExpAll_v63_5y Int_FreeExpTR_TRCapex50_v63_5y Int_AllProjects_v63_5y Ext_AllProjects_v63_5y
Int_OnlandTR_v63_5y Int_OnlandGe_v63_5y Int_OnlandAz_v63_5y Int_OnlandAm_v63_5y Int_GECONoLeg_v63_5y"
G2="Int_TCasp_v63_5y Ext_TCasp_v63_5y"
for s in $INT_SENS; do G2="$G2 Int_TCasp_${s}_v63_5y"; done
for s in $EXT_SENS; do G2="$G2 Ext_TCasp_${s}_v63_5y"; done
G2="$G2 Int_Onland2RTCasp_v63_5y Int_GECOTCasp_v63_5y Int_TCasp_KazPriceHigh_v63_5y Int_TCasp_KazPriceLow_v63_5y"
G3=""
for s in $INT_SENS; do G3="$G3 Int_AllProjects_${s}_v63_5y"; done
for s in $EXT_SENS; do G3="$G3 Ext_AllProjects_${s}_v63_5y"; done
ZIP1=epm/output/v63_routes_allprojects_${DATE}.zip
ZIP2=epm/output/v63_tcasp_${DATE}.zip
ZIP3=epm/output/v63_allprojects_tornado_${DATE}.zip
ALL="$G1 $G2 $G3"
NALL=$(echo $ALL | wc -w)

# Before anything runs: the group sizes and every column in the scenario file.
if [ "$(echo $G1 | wc -w) $(echo $G2 | wc -w) $(echo $G3 | wc -w)" != "9 34 28" ]; then
    echo "group sizes $(echo $G1 | wc -w) $(echo $G2 | wc -w) $(echo $G3 | wc -w), expected 9 34 28"
    echo "STOPPED before any run"
    exit 2
fi
if [ ! -f "$FOLDER/$FILE" ]; then
    echo "$FOLDER/$FILE missing (git pull, then dvc pull -r r2)"
    echo "STOPPED before any run"
    exit 2
fi
header=",$(head -n 1 "$FOLDER/$FILE" | tr -d '\r'),"
gap=0
for col in $ALL; do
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
    "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --list -S $ALL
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
PIDS2=""
PIDS3=""
DONE1=0
DONE2=0
DONE3=0
group_check() {  # writes the zip of each group once all its launchers have started and ended
    for g in 1 2 3; do
        eval "gdone=\$DONE$g; pids=\$PIDS$g; cols=\$G$g; zip=\$ZIP$g"
        [ "$gdone" -eq 0 ] || continue
        [ "$(echo $pids | wc -w)" -eq "$(echo $cols | wc -w)" ] || continue
        alive=0
        for p in $pids; do
            kill -0 "$p" 2>/dev/null && alive=1
        done
        [ "$alive" -eq 0 ] || continue
        # shellcheck disable=SC2086
        n=$(make_zip "$zip" $cols)
        echo "=== group G$g ended, $(date '+%Y-%m-%d %H:%M:%S'): $n of $(echo $cols | wc -w) scenario zips, $zip"
        eval "DONE$g=1"
    done
}

mkdir -p "$WORK"
echo "v6.3 project lot, $NALL runs, labels ${PREFIX}_<scenario>_${DATE}, at most $MAXRUNS runs alive, $(date '+%Y-%m-%d %H:%M:%S')"
i=0
for col in $ALL; do
    i=$((i + 1))
    if ! slot_free; then
        echo "$(date '+%H:%M:%S') $col waits for a slot ($(runs_alive) runs alive, $(free_gb) GB free)"
    fi
    while true; do
        while ! slot_free; do
            group_check
            sleep 30
        done
        sleep 30
        slot_free && break
    done
    echo "$(date '+%H:%M:%S') launch $i of $NALL: $col ($(runs_alive) runs alive, $(free_gb) GB free)"
    "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --allow_running \
        --work "$WORK" -S "$col" &
    pid=$!
    case " $(echo $G1) " in *" $col "*) PIDS1="$PIDS1 $pid" ;; esac
    case " $(echo $G2) " in *" $col "*) PIDS2="$PIDS2 $pid" ;; esac
    case " $(echo $G3) " in *" $col "*) PIDS3="$PIDS3 $pid" ;; esac
    sleep 90  # the new run shows in ps before the next count
    group_check
done

code=0
while true; do
    group_check
    alive=0
    for p in $PIDS1 $PIDS2 $PIDS3; do
        kill -0 "$p" 2>/dev/null && alive=1
    done
    [ "$alive" -eq 0 ] && break
    sleep 30
done
group_check
for p in $PIDS1 $PIDS2 $PIDS3; do
    wait "$p" || code=1
done

have=0
for col in $ALL; do
    [ -f "$(zip_of "$col")" ] && have=$((have + 1))
done
echo ""
echo "=== end of the lot, $(date '+%Y-%m-%d %H:%M:%S'): $have of $NALL scenario zips, launchers exit $code, $ZIP1 $ZIP2 $ZIP3"
if [ "$have" -eq "$NALL" ] && [ "$code" -eq 0 ]; then
    echo "lot complete"
    exit 0
fi
echo "lot incomplete: relaunch the same command, finished runs are skipped"
exit 1
