"""Step 2: run the Poncelet MILP (gams/OptimizationModel_MDV.gms) once per season.

Each season has its own folder in outputs/2_poncelet/Q<n>/ with its input workbook. The
model file is the Albania/BiH model, unchanged; only the input file name is pointed at the
season's workbook in the run copy. Each solve is checked in the listing file.
"""
import re
import subprocess

import pandas as pd

import config as cfg

# GAMS model status: 1 optimal, 2 locally optimal, 8 integer solution (gap not closed)
ACCEPTED_MODEL_STATUS = {1, 2, 8}


def run_season(folder):
    inputs = sorted(folder.glob("OptInput_MDV_Q*.xlsx"))
    if len(inputs) != 1:
        raise FileNotFoundError(f"{folder}: expected one OptInput workbook; run step1 first")
    stem = inputs[0].stem
    model = folder / cfg.GAMS_MODEL.name
    model.write_text(cfg.GAMS_MODEL.read_text().replace(cfg.GAMS_INPUT_NAME_IN_MODEL, stem))
    # The model sets optfile=1. Albania/BiH used CPLEX defaults; MDV seasons need a time limit.
    (folder / "cplex.opt").write_text(
        f"dettilim {cfg.MIP_DET_TIME_LIMIT_TICKS}\nthreads {cfg.MIP_THREADS}\n"
        f"epgap {cfg.MIP_REL_GAP}\ntilim {cfg.MIP_TIME_LIMIT_S}\n")
    for stale in ("Results.gdx", model.with_suffix(".lst").name):
        (folder / stale).unlink(missing_ok=True)

    log = folder / "gams_run.log"
    with open(log, "w") as fh:
        proc = subprocess.run([str(cfg.GAMS_EXE), model.name, "lo=3"],
                              cwd=folder, stdout=fh, stderr=subprocess.STDOUT)
    lst = model.with_suffix(".lst")
    if proc.returncode != 0 or not lst.exists():
        tail = log.read_text(errors="replace").splitlines()[-25:]
        raise RuntimeError(f"GAMS failed in {folder.name} (return code {proc.returncode}). "
                           "Log tail:\n" + "\n".join(tail))

    text = lst.read_text(errors="replace")
    model_status = [int(m) for m in re.findall(r"\*\*\*\* MODEL STATUS\s+(\d+)", text)]
    solver_status = [int(m) for m in re.findall(r"\*\*\*\* SOLVER STATUS\s+(\d+)", text)]
    if len(model_status) != 1:
        raise RuntimeError(f"{folder.name}: expected 1 solve, found {len(model_status)}; see {lst}")
    # solver status 1 normal completion, 3 resource interrupt (time limit) with a solution
    if model_status[0] not in ACCEPTED_MODEL_STATUS or solver_status[0] not in (1, 3):
        raise RuntimeError(f"{folder.name}: no usable solution (model status {model_status[0]}, "
                           f"solver status {solver_status[0]}); see {lst}")
    if not (folder / "Results.gdx").exists():
        raise RuntimeError(f"{folder.name}: Results.gdx was not written")
    if solver_status[0] == 3 and "deterministic time limit" not in log.read_text(errors="replace").lower():
        raise RuntimeError(f"{folder.name}: stopped by the wall-clock limit (MIP_TIME_LIMIT_S), not the "
                           "deterministic one; the days would not be reproducible. Raise MIP_TIME_LIMIT_S.")
    obj = re.search(r"MIP Solution:\s+([0-9.eE+-]+)", text)
    best = re.search(r"Best possible:\s+([0-9.eE+-]+)", text)
    stop = "normal" if solver_status[0] == 1 else "deterministic time limit"
    return {"season": folder.name, "model_status": model_status[0], "solver_status": solver_status[0], "stop": stop,
            "objective": float(obj.group(1)) if obj else None,
            "best_possible": float(best.group(1)) if best else None}


def main():
    folders = sorted(p for p in cfg.DIR_PONCELET.glob("Q*") if p.is_dir())
    if not folders:
        raise FileNotFoundError("No season folders in 2_poncelet; run step1_prepare_input.py first")
    rows = []
    for folder in folders:
        r = run_season(folder)
        if r["objective"] and r["best_possible"] is not None:
            r["rel_gap"] = (r["objective"] - r["best_possible"]) / r["objective"]
        rows.append(r)
        print(f"[step2] {r['season']}: objective {r['objective']}, best possible {r['best_possible']}, "
              f"gap {r.get('rel_gap', float('nan')):.1%} ({r['stop']})", flush=True)
    pd.DataFrame(rows).to_csv(cfg.DIR_PONCELET / "solve_summary.csv", index=False)


if __name__ == "__main__":
    main()
