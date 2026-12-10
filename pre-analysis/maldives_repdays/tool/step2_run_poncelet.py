"""Step 2: run Poncelet MILP models concurrently, one per season."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
import re
import subprocess
import time

import pandas as pd

import config as cfg

# GAMS model status: 1 optimal, 2 locally optimal, 8 integer solution (gap not closed)
ACCEPTED_MODEL_STATUS = {1, 2, 8}
HEARTBEAT_SECONDS = 120


def _stamp():
    return datetime.now().strftime("%H:%M:%S")


def run_season(folder):
    started = time.monotonic()
    print(f"[{_stamp()}] {folder.name}: starting optimization", flush=True)
    inputs = sorted(folder.glob("OptInput_MDV_Q*.xlsx"))
    if len(inputs) != 1:
        raise FileNotFoundError(f"{folder}: expected one OptInput workbook; run step1 first")
    stem = inputs[0].stem
    model = folder / cfg.GAMS_MODEL.name
    model.write_text(cfg.GAMS_MODEL.read_text().replace(cfg.GAMS_INPUT_NAME_IN_MODEL, stem))
    # Preserve original optimization settings and reduce CPLEX progress reporting overhead.
    (folder / "cplex.opt").write_text(
        f"dettilim {cfg.MIP_DET_TIME_LIMIT_TICKS}\nthreads {cfg.MIP_THREADS}\n"
        f"epgap {cfg.MIP_REL_GAP}\ntilim {cfg.MIP_TIME_LIMIT_S}\n"
        "mipdisplay 2\nmipinterval 5000\n")
    for stale in ("Results.gdx", model.with_suffix(".lst").name):
        (folder / stale).unlink(missing_ok=True)

    log = folder / "gams_run.log"
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen([str(cfg.GAMS_EXE), model.name, "lo=3"],
                                cwd=folder, stdout=fh, stderr=subprocess.STDOUT)
        next_heartbeat = started + HEARTBEAT_SECONDS
        while proc.poll() is None:
            remaining = next_heartbeat - time.monotonic()
            if remaining <= 0:
                elapsed = time.monotonic() - started
                print(f"[{_stamp()}] {folder.name}: still running; elapsed {elapsed:.0f}s", flush=True)
                next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
                remaining = HEARTBEAT_SECONDS
            time.sleep(min(1.0, max(0.05, remaining)))
        returncode = proc.returncode

    lst = model.with_suffix(".lst")
    if returncode != 0 or not lst.exists():
        tail = log.read_text(errors="replace").splitlines()[-25:]
        raise RuntimeError(f"GAMS failed in {folder.name} (return code {returncode}). "
                           "Log tail:\n" + "\n".join(tail))

    text = lst.read_text(errors="replace")
    model_status = [int(m) for m in re.findall(r"\*\*\*\* MODEL STATUS\s+(\d+)", text)]
    solver_status = [int(m) for m in re.findall(r"\*\*\*\* SOLVER STATUS\s+(\d+)", text)]
    if len(model_status) != 1:
        raise RuntimeError(f"{folder.name}: expected 1 solve, found {len(model_status)}; see {lst}")
    if len(solver_status) != 1:
        raise RuntimeError(f"{folder.name}: expected 1 solver status, found {len(solver_status)}; see {lst}")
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
    elapsed = round(time.monotonic() - started, 2)
    print(f"[{_stamp()}] {folder.name}: finished ({stop}) in {elapsed:.1f}s", flush=True)
    return {"season": folder.name, "model_status": model_status[0], "solver_status": solver_status[0],
            "stop": stop, "objective": float(obj.group(1)) if obj else None,
            "best_possible": float(best.group(1)) if best else None}


def main():
    folders = sorted(p for p in cfg.DIR_PONCELET.glob("Q*") if p.is_dir())
    if not folders:
        raise FileNotFoundError("No season folders in 2_poncelet; run step1_prepare_input.py first")
    requested = getattr(cfg, "PARALLEL_SEASONS", 4)
    if not isinstance(requested, int) or isinstance(requested, bool) or requested < 1:
        raise ValueError("PARALLEL_SEASONS must be a positive integer")
    workers = min(requested, len(folders))
    threads = cfg.MIP_THREADS
    cpus = os.cpu_count() or 1
    print(f"[{_stamp()}] [step2] Running {len(folders)} seasons with {workers} parallel workers; "
          f"{threads} CPLEX threads per solve ({cpus} logical CPUs)", flush=True)
    if threads <= 0 or workers * threads > cpus:
        print("[step2] WARNING: solver thread allocation may oversubscribe CPUs", flush=True)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_season, folder): folder for folder in folders}
        for future in as_completed(futures):
            folder = futures[future]
            try:
                r = future.result()
            except Exception as exc:
                raise RuntimeError(f"Season {folder.name} failed") from exc
            if r["objective"] and r["best_possible"] is not None:
                r["rel_gap"] = (r["objective"] - r["best_possible"]) / r["objective"]
            rows.append(r)
            print(f"[{_stamp()}] [step2] {r['season']}: objective {r['objective']}, "
                  f"best possible {r['best_possible']}, gap {r.get('rel_gap', float('nan')):.1%} "
                  f"({r['stop']}); {len(rows)}/{len(folders)} complete", flush=True)
    pd.DataFrame(rows).sort_values("season").to_csv(cfg.DIR_PONCELET / "solve_summary.csv", index=False)


if __name__ == "__main__":
    main()
