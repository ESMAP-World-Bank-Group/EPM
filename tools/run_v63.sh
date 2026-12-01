#!/usr/bin/env bash
# v6.3 runs on the five-year grid: 32 runs in two waves, one wave after the other, all from scenarios_v63.csv.
#
#     bash tools/run_v63.sh              both waves, W1 then W2
#     bash tools/run_v63.sh W2           only the waves named, in the order given
#     bash tools/run_v63.sh --list       print the plan and what is already there, run nothing
#
# For the server, inside tmux or screen, with the conda environment of the model active. Each wave is one
# call of tools/run_parallel.py: one zip per scenario, epm/output/<prefix>_<scenario>_<date>.zip, then one zip
# per wave, epm/output/v63_wave<n>_<date>.zip, that holds the scenario zips of the wave.
#
# Resumable: a scenario whose zip is complete is skipped, so the same command can be relaunched. A scenario
# that fails does not stop the others and a wave that fails does not stop the next wave. The last lines give
# the count of zips per wave. Logs and status.csv: epm/output/_parallel/<prefix>_<date>.
#
# Waves. A column reads <Scope>_<Case>[_<Variant>]_v63_5y. Key cases first, so their results come first.
#   W1  14 runs, prefix v63c5   Int and Ext Base BSSC GECO Onland2R (TYNDP 2026 borders in Int),
#                               Int Base BSSC GECO with the v6.2 borders (T24) and with the 2025 borders held (Fixed)
#   W2  18 runs, prefix v63s5   Int Base BSSC GECO: GeorgiaPolicy WorldGasHigh WorldGasLow EU24NT
#                               Ext Base BSSC GECO: EUCBAM EU24NT
#
# RUN_JOBS (default 3) sets the scenarios alive at the same time. RUN_DATE (default 20261202) is the date of
# the labels: keep the date of the first launch when relaunching, or finished runs start again.
# PYTHON (default python) is the interpreter.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261202}
JOBS=${RUN_JOBS:-3}
PY=${PYTHON:-python}
FILE=scenarios_v63.csv
FOLDER=epm/input/data_blacksea
ORDER="W1 W2"

define() {  # sets PREFIX and COLS for the wave named
    COLS=""
    case "$1" in
        W1)
            PREFIX=v63c5
            for c in Base BSSC GECO Onland2R; do COLS="$COLS Int_${c}_v63_5y"; done
            for c in Base BSSC GECO Onland2R; do COLS="$COLS Ext_${c}_v63_5y"; done
            for v in T24 Fixed; do
                for c in Base BSSC GECO; do COLS="$COLS Int_${c}_${v}_v63_5y"; done
            done
            ;;
        W2)
            PREFIX=v63s5
            for s in GeorgiaPolicy WorldGasHigh WorldGasLow EU24NT; do
                for c in Base BSSC GECO; do COLS="$COLS Int_${c}_${s}_v63_5y"; done
            done
            for s in EUCBAM EU24NT; do
                for c in Base BSSC GECO; do COLS="$COLS Ext_${c}_${s}_v63_5y"; done
            done
            ;;
        *) echo "unknown wave: $1 (waves: $ORDER)"; exit 2 ;;
    esac
}

LIST=""
WAVES=""
for arg in "$@"; do
    if [ "$arg" = "--list" ]; then LIST="--list"; else WAVES="$WAVES $arg"; fi
done
[ -n "$WAVES" ] || WAVES=$ORDER

# Before anything runs: every wave is known and every column is in the scenario file.
if [ ! -f "$FOLDER/$FILE" ]; then
    echo "STOPPED before any run: $FOLDER/$FILE missing (git pull, then dvc pull -r r2)"
    exit 2
fi
header=",$(head -n 1 "$FOLDER/$FILE" | tr -d '\r'),"
gap=0
for wave in $WAVES; do
    define "$wave"
    for col in $COLS; do
        case "$header" in
            *",$col,"*) ;;
            *) echo "wave $wave: column not in $FILE: $col"; gap=1 ;;
        esac
    done
done
if [ "$gap" -ne 0 ]; then
    echo "STOPPED before any run: the input folder does not hold v6.3 (see the lines above)"
    exit 2
fi

echo "v6.3 runs, waves:$WAVES, $JOBS at a time, labels <prefix>_<scenario>_${DATE}, $(date '+%Y-%m-%d %H:%M:%S')"
summary=""
bad=0
for wave in $WAVES; do
    define "$wave"
    echo ""
    echo "=== wave $wave ($PREFIX, $(echo $COLS | wc -w) runs), $(date '+%Y-%m-%d %H:%M:%S')"
    # shellcheck disable=SC2086
    "$PY" tools/run_parallel.py --scenarios "$FILE" --prefix "$PREFIX" --date "$DATE" --jobs "$JOBS" $LIST -S $COLS
    code=$?
    [ -n "$LIST" ] && continue
    found=""; have=0; want=0
    for col in $COLS; do
        want=$((want + 1))
        z="epm/output/${PREFIX}_${col}_${DATE}.zip"
        if [ -f "$z" ]; then found="$found $z"; have=$((have + 1)); fi
    done
    wavezip="epm/output/v63_wave${wave#W}_${DATE}.zip"
    if [ "$have" -gt 0 ]; then
        # shellcheck disable=SC2086
        "$PY" -m zipfile -c "$wavezip" $found
    fi
    [ "$have" -eq "$want" ] && [ "$code" -eq 0 ] || bad=1
    summary="$summary
wave $wave: $have of $want scenario zips, launcher exit $code, $wavezip"
done

if [ -z "$LIST" ]; then
    echo ""
    echo "=== end of the v6.3 runs, $(date '+%Y-%m-%d %H:%M:%S')$summary"
    [ "$bad" -eq 0 ] && echo "every wave complete" || echo "at least one wave is incomplete: relaunch the same command, finished runs are skipped"
fi
exit "$bad"
