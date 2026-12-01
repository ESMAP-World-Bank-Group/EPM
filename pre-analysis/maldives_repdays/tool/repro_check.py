"""Run the workflow twice with a short deterministic limit and check the same days come out."""
import shutil

import pandas as pd

import config as cfg
import step1_prepare_input
import step2_run_poncelet
import step3_build_epm_inputs

cfg.MIP_DET_TIME_LIMIT_TICKS = 40_000  # ~1.5 min per season: enough to test reproducibility
picks = []
for run in (1, 2):
    cfg.set_output(cfg.ROOT / "outputs_repro" / f"run{run}")
    step1_prepare_input.main()
    step2_run_poncelet.main()
    step3_build_epm_inputs.main()
    picks.append(pd.read_csv(cfg.DIR_REPDAYS / "repdays.csv")[["q", "d", "date", "weight"]])
same = picks[0].equals(picks[1])
print("REPRODUCIBLE" if same else "DIFFERENT", "\n", pd.concat(picks, axis=1).to_string())
shutil.rmtree(cfg.ROOT / "outputs_repro") if same else None
