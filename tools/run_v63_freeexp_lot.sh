#!/usr/bin/env bash
# v6.3 FreeExp lot of 2026-12-04: six Int runs on the five-year grid, prefix v63y5, one zip of the lot.
#   Int_FreeExp_CBAMBan_v63_5y            scenarios_v63_freeexp_cbam.csv (tools/build_v63_freeexp_cbam.py)
#   Int_FreeExpTR_v63_5y, Int_FreeExpTR_WorldGasHigh_v63_5y,
#   Int_FreeExp_Capex50_v63_5y, Int_FreeExp_Capex75_v63_5y, Int_FreeExp_Capex150_v63_5y
#                                         scenarios_v63_freeexp_lot2.csv (tools/build_v63_freeexp_lot2.py)
#
#     nohup bash tools/run_v63_freeexp_lot.sh > epm/output/v63_freeexp_lot.log 2>&1 &
#     bash tools/run_v63_freeexp_lot.sh --list     print the plan and what is already there, run nothing
#
# For the server, with the conda environment of the model active. An Int five-year run takes about 22 GB of the
# server, so three runs at a time is the ceiling. The script first waits for tools/run_v63.sh to end (the ArTur
# waves), then stops if a GAMS process is still alive. It then runs three at a time: the CBAMBan run in one slot,
# started first so that it lands first, and the five others in two slots, the two FreeExpTR runs first. One call
# of tools/run_parallel.py per scenario file; logs and status.csv in epm/output/_parallel/v63y5_<date>.
#
# Resumable: a scenario whose zip is complete is skipped, so the same command can be relaunched. The last line
# gives the count of scenario zips; epm/output/v63_freeexp_lot_<date>.zip holds the scenario zips of the lot.
# To stop the lot: pkill -f run_v63_freeexp_lot.sh; pkill -f 'run_parallel.py --scenarios scenarios_v63_freeexp'
# (a launcher that receives the signal stops its runs, GAMS included).
# RUN_DATE (default 20261204) is the date of the labels; PYTHON (default python) is the interpreter.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261204}
PY=${PYTHON:-python}
PREFIX=v63y5
FOLDER=epm/input/data_blacksea
CBAM_FILE=scenarios_v63_freeexp_cbam.csv
CBAM_COLS="Int_FreeExp_CBAMBan_v63_5y"
LOT_FILE=scenarios_v63_freeexp_lot2.csv
LOT_COLS="Int_FreeExpTR_v63_5y Int_FreeExpTR_WorldGasHigh_v63_5y Int_FreeExp_Capex50_v63_5y Int_FreeExp_Capex75_v63_5y Int_FreeExp_Capex150_v63_5y"

# Before anything runs: every column is in its scenario file.
gap=0
for pair in "$CBAM_FILE:$CBAM_COLS" "$LOT_FILE:$LOT_COLS"; do
    file=${pair%%:*}
    cols=${pair#*:}
    if [ ! -f "$FOLDER/$file" ]; then
        echo "$FOLDER/$file missing (git pull, then dvc pull -r r2)"
        gap=1
        continue
    fi
    header=",$(head -n 1 "$FOLDER/$file" | tr -d '\r'),"
    for col in $cols; do
        case "$header" in
            *",$col,"*) ;;
            *) echo "column not in $file: $col"; gap=1 ;;
        esac
    done
done
if [ "$gap" -ne 0 ]; then
    echo "STOPPED before any run (see the lines above)"
    exit 2
fi

if [ "${1:-}" = "--list" ]; then
    # shellcheck disable=SC2086
    "$PY" tools/run_parallel.py --scenarios "$CBAM_FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 --list -S $CBAM_COLS
    # shellcheck disable=SC2086
    "$PY" tools/run_parallel.py --scenarios "$LOT_FILE" --prefix "$PREFIX" --date "$DATE" --jobs 2 --list -S $LOT_COLS
    exit 0
fi

echo "v6.3 FreeExp lot, 6 runs, labels ${PREFIX}_<scenario>_${DATE}, $(date '+%Y-%m-%d %H:%M:%S')"
if ps -eo args= | grep -q '[r]un_v63\.sh'; then
    echo "waiting for tools/run_v63.sh to end, $(date '+%H:%M:%S')"
    while ps -eo args= | grep -q '[r]un_v63\.sh'; do sleep 60; done
    echo "tools/run_v63.sh ended, $(date '+%H:%M:%S')"
fi
alive=$(ps -eo comm= | grep -i '^gams' | sort -u | tr '\n' ' ')
if [ -n "$alive" ]; then
    echo "STOPPED before any run: a GAMS process is alive (${alive% }), and three runs at a time is the ceiling"
    exit 2
fi

# CBAMBan in its own slot; the five others a minute later in two slots, next to it (--allow_running).
# shellcheck disable=SC2086
"$PY" tools/run_parallel.py --scenarios "$CBAM_FILE" --prefix "$PREFIX" --date "$DATE" --jobs 1 -S $CBAM_COLS &
cbam=$!
sleep 60
# shellcheck disable=SC2086
"$PY" tools/run_parallel.py --scenarios "$LOT_FILE" --prefix "$PREFIX" --date "$DATE" --jobs 2 --allow_running -S $LOT_COLS
code_lot=$?
wait "$cbam"
code_cbam=$?

found=""
have=0
want=0
for col in $CBAM_COLS $LOT_COLS; do
    want=$((want + 1))
    z="epm/output/${PREFIX}_${col}_${DATE}.zip"
    if [ -f "$z" ]; then
        found="$found $z"
        have=$((have + 1))
    fi
done
lotzip="epm/output/v63_freeexp_lot_${DATE}.zip"
if [ "$have" -gt 0 ]; then
    # shellcheck disable=SC2086
    "$PY" -m zipfile -c "$lotzip" $found
fi
echo ""
echo "=== end of the lot, $(date '+%Y-%m-%d %H:%M:%S'): $have of $want scenario zips, launcher exit $code_cbam (CBAMBan) and $code_lot (the five), $lotzip"
if [ "$have" -eq "$want" ] && [ "$code_cbam" -eq 0 ] && [ "$code_lot" -eq 0 ]; then
    echo "lot complete"
    exit 0
fi
echo "lot incomplete: relaunch the same command, finished runs are skipped"
exit 1
