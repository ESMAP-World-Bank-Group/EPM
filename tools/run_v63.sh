#!/usr/bin/env bash
# v6.3 runs on the five-year grid: 32 central runs in two waves from scenarios_v63.csv (W1, W2), the 58 runs
# of the sensitivity screen in two waves from scenarios_v63_screen.csv (W3, W4), the 87 runs of screen 2
# in four waves from scenarios_v63_screen2.csv (W5 to W8), then the 32 runs of the Armenia to Türkiye line in two
# waves from scenarios_v63_artur.csv (W9, W10). One wave after the other.
#
#     bash tools/run_v63.sh              the central waves, W1 then W2
#     bash tools/run_v63.sh W3 W4        only the waves named, in the order given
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
#   W3  32 runs, prefix v63x5   screen, Base and Onland2R: the 13 sensitivities of every case, then the 6 that
#                               W2 holds for the other cases (Onland2R only)
#   W4  26 runs, prefix v63x5   screen, BSSC and GECO: the 13 sensitivities of every case
#   The screen inputs are built by tools/build_v63_screen.py (new files only, every v6.2 file unchanged).
#   W5   4 runs, prefix v63y5   screen 2, centrals: Int and Ext FreeExp (corridor lines as candidates) and
#                               AllCorridors (every corridor forced)
#   W6  21 runs, prefix v63y5   screen 2, AllCorridors: the 14 Int sensitivities, then the 7 Ext sensitivities
#   W7  35 runs, prefix v63y5   screen 2, the 7 new Int sensitivities (TYNDP 2026 LEV and HEV, TYNDP 2024 GA and
#                               DE, CBAMBan, NoNukeAM, NoNukeEU) on Base BSSC GECO Onland2R AllCorridors
#   W8  27 runs, prefix v63y5   screen 2, FreeExp: 20 Int sensitivities (all but CBAMBan), then 7 Ext
#   The screen 2 inputs are built by tools/build_v63_screen2.py (new files only, every earlier file unchanged).
#   W9  13 runs, prefix v63a5   ArTur (Armenia to EastAna, 500 MW from 2032): Int and Ext centrals, the 9 Int
#                               sensitivities closest to Armenia, then Int Onland2R and GECO with ArTur added
#   W10 19 runs, prefix v63a5   ArTur: the 12 other Int sensitivities, then the 7 Ext sensitivities
#   The ArTur inputs are built by tools/build_v63_artur.py (new files only, every earlier file unchanged).
#
# RUN_JOBS (default 3) sets the scenarios alive at the same time. RUN_DATE (default 20261202) is the date of
# the labels: keep the date of the first launch when relaunching, or finished runs start again.
# PYTHON (default python) is the interpreter.
set -u
cd "$(dirname "$0")/.." || exit 2

DATE=${RUN_DATE:-20261202}
JOBS=${RUN_JOBS:-3}
PY=${PYTHON:-python}
FOLDER=epm/input/data_blacksea
ORDER="W1 W2"
KNOWN="W1 W2 W3 W4 W5 W6 W7 W8 W9 W10"
# the screen: sensitivities run on every case, and those W2 runs on Base BSSC GECO only
SCREEN_INT="CaucasusGasNetback ArmeniaGasV61 EUDataCentres EUNuclearDelay EUREPlan CaucasusRESigned NoCTN RussiaOpen"
SCREEN_EXT="EU26LEV EU26HEV EU24GA EU24DE EU24NTCBAM"
# screen 2: every Int and Ext sensitivity so far, and the 7 new Int ones
ALL_INT="T24 Fixed GeorgiaPolicy WorldGasHigh WorldGasLow EU24NT $SCREEN_INT"
ALL_EXT="EUCBAM EU24NT $SCREEN_EXT"
NEW_INT="EU26LEV EU26HEV EU24GA EU24DE CBAMBan NoNukeAM NoNukeEU"
# ArTur: the Int sensitivities closest to Armenia first, then the others
ARTUR_AM="NoCTN NoNukeAM ArmeniaGasV61 CaucasusGasNetback CaucasusRESigned GeorgiaPolicy RussiaOpen WorldGasHigh WorldGasLow"
ARTUR_INT="T24 Fixed EU24NT EU26LEV EU26HEV EU24GA EU24DE CBAMBan NoNukeEU EUDataCentres EUNuclearDelay EUREPlan"

define() {  # sets FILE, PREFIX and COLS for the wave named
    COLS=""
    FILE=scenarios_v63.csv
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
        W3|W4)
            PREFIX=v63x5
            FILE=scenarios_v63_screen.csv
            if [ "$1" = W3 ]; then CASES="Base Onland2R"; else CASES="BSSC GECO"; fi
            for s in $SCREEN_INT; do
                for c in $CASES; do COLS="$COLS Int_${c}_${s}_v63_5y"; done
            done
            for s in $SCREEN_EXT; do
                for c in $CASES; do COLS="$COLS Ext_${c}_${s}_v63_5y"; done
            done
            if [ "$1" = W3 ]; then
                for s in WorldGasHigh WorldGasLow EU24NT GeorgiaPolicy; do COLS="$COLS Int_Onland2R_${s}_v63_5y"; done
                for s in EUCBAM EU24NT; do COLS="$COLS Ext_Onland2R_${s}_v63_5y"; done
            fi
            ;;
        W5|W6|W7|W8)
            PREFIX=v63y5
            FILE=scenarios_v63_screen2.csv
            case "$1" in
                W5) COLS="Int_FreeExp_v63_5y Ext_FreeExp_v63_5y Int_AllCorridors_v63_5y Ext_AllCorridors_v63_5y" ;;
                W6)
                    for s in $ALL_INT; do COLS="$COLS Int_AllCorridors_${s}_v63_5y"; done
                    for s in $ALL_EXT; do COLS="$COLS Ext_AllCorridors_${s}_v63_5y"; done
                    ;;
                W7)
                    for s in $NEW_INT; do
                        for c in Base BSSC GECO Onland2R AllCorridors; do COLS="$COLS Int_${c}_${s}_v63_5y"; done
                    done
                    ;;
                W8)
                    for s in $ALL_INT $NEW_INT; do
                        [ "$s" = CBAMBan ] || COLS="$COLS Int_FreeExp_${s}_v63_5y"
                    done
                    for s in $ALL_EXT; do COLS="$COLS Ext_FreeExp_${s}_v63_5y"; done
                    ;;
            esac
            ;;
        W9|W10)
            PREFIX=v63a5
            FILE=scenarios_v63_artur.csv
            if [ "$1" = W9 ]; then
                COLS="Int_ArTur_v63_5y Ext_ArTur_v63_5y"
                for s in $ARTUR_AM; do COLS="$COLS Int_ArTur_${s}_v63_5y"; done
                COLS="$COLS Int_Onland2RArTur_v63_5y Int_GECOArTur_v63_5y"
            else
                for s in $ARTUR_INT; do COLS="$COLS Int_ArTur_${s}_v63_5y"; done
                for s in $ALL_EXT; do COLS="$COLS Ext_ArTur_${s}_v63_5y"; done
            fi
            ;;
        *) echo "unknown wave: $1 (waves: $KNOWN)"; exit 2 ;;
    esac
}

LIST=""
WAVES=""
for arg in "$@"; do
    if [ "$arg" = "--list" ]; then LIST="--list"; else WAVES="$WAVES $arg"; fi
done
[ -n "$WAVES" ] || WAVES=$ORDER

# Before anything runs: every wave is known and every column is in the scenario file of its wave.
gap=0
for wave in $WAVES; do
    define "$wave"
    if [ ! -f "$FOLDER/$FILE" ]; then
        echo "wave $wave: $FOLDER/$FILE missing (git pull, then dvc pull -r r2)"
        gap=1
        continue
    fi
    header=",$(head -n 1 "$FOLDER/$FILE" | tr -d '\r'),"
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
