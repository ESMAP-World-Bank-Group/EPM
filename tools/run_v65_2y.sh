#!/usr/bin/env bash
# v6.5 key runs on the two-year grid (2026-12-15): Int Base, BSSC, GECO and Onland2R of scenarios_v65_2y.csv
# (tools/build_v65_2y.py), prefix v65y2, JOBS (default 2) at a time, then one zip:
#    epm/output/v65_2y_key_<date>.zip      progress: tail epm/output/v65_2y.log
#
#     setsid systemd-run --user --scope --unit=v65y2 bash tools/run_v65_2y.sh >> epm/output/v65_2y.log 2>&1 < /dev/null &
#
# For the server, with the conda environment of the model active. About 55 min and 10 GB per run when alone (v6.2
# two-year Baseline), so about 2 h at two at a time. tools/run_parallel.py refuses to start while another GAMS process
# is alive, and starts a second run only when MIN_FREE_GB (default 20) of memory are available.
# Resumable: a scenario whose zip holds its epmresults.gdx is skipped, so the same command can be relaunched.
# To stop: pkill -f run_v65_2y.sh; pkill -f 'run_parallel.py --scenarios scenarios_v65_2y'
# RUN_DATE (default 20261215) is the date of the labels; PYTHON (default python) is the interpreter.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261215}
PY=${PYTHON:-python}
JOBS=${JOBS:-2}
MINFREE=${MIN_FREE_GB:-20}
PREFIX=v65y2
FOLDER=epm/input/data_blacksea
FILE=scenarios_v65_2y.csv
OUT=epm/output/v65_2y_key_${DATE}.zip

COLS=$("$PY" tools/build_v65_2y.py --lots | tr -d '\r')
N=$(echo $COLS | wc -w)
if [ "$N" -ne 4 ]; then
    echo "$N scenarios from tools/build_v65_2y.py --lots, expected 4"
    echo "STOPPED before any run"
    exit 2
fi
for f in "$FOLDER/$FILE" "$FOLDER/supply/pGenDataInput_v63_2y.csv" "$FOLDER/supply/pStorageDataInput_v6_2y.csv" \
         "$FOLDER/y_2y.csv"; do
    if [ ! -f "$f" ]; then
        echo "$f missing (git pull, then dvc pull -r r2)"
        echo "STOPPED before any run"
        exit 2
    fi
done

echo "v6.5 two-year key runs: $COLS, $JOBS at a time, labels ${PREFIX}_<scenario>_${DATE}, $(date '+%Y-%m-%d %H:%M:%S')"
# shellcheck disable=SC2086
"$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs "$JOBS" \
    --min_free_gb "$MINFREE" -S $COLS
code=$?

found=""
have=0
for c in $COLS; do
    z="epm/output/${PREFIX}_${c}_${DATE}.zip"
    if "$PY" -c "import sys; sys.path.insert(0, 'tools'); import run_sequential as rs; from pathlib import Path; \
sys.exit(0 if rs.zip_ok(Path(sys.argv[1]), sys.argv[2]) else 1)" "$z" "$c" 2>/dev/null; then
        found="$found $z"
        have=$((have + 1))
    else
        echo "  missing or incomplete: $c"
    fi
done
if [ "$have" -gt 0 ]; then
    # shellcheck disable=SC2086
    "$PY" -m zipfile -c "$OUT.part" $found && mv -f "$OUT.part" "$OUT"
fi
echo ""
echo "=== end of the v6.5 two-year key runs, $(date '+%Y-%m-%d %H:%M:%S'): $have of 4 scenario zips in $OUT, exit $code"
if [ "$have" -eq 4 ] && [ "$code" -eq 0 ]; then
    echo "v6.5 two-year complete"
    exit 0
fi
echo "v6.5 two-year incomplete: relaunch the same command, finished runs are skipped"
exit 1
