"""Compare the three time setups: 10 rep days, 1 rep week and 2 rep weeks per season.

    <EPM venv>\\python.exe plot_compare.py

Reads outputs/ (10 days), outputs_week1/ and outputs_week2/ (00:00 weeks). Writes to outputs_compare/:
  timeseries_compare.png  the hours EPM sees in each setup (system load, PV, wind), Q1 and Q2
  summary_metrics.csv     largest energy and duration-curve error per kind of profile, per setup
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_compare"
SERIES = [  # column, label, colour (reference categorical slots 1-3, as plot_summary.py)
    ("Load_system", "System load (per unit of annual peak)", "#2a78d6"),
    ("Male_PV", "Solar PV (capacity factor)", "#eb6834"),
    ("Male_OffshoreWind", "Offshore wind (capacity factor)", "#1baf7a"),
]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
GROUPS = {"Island loads": "Load_", "Fixed PV": "_PV", "Tracking PV": "_PV1AX|_PV2AX",
          "Onshore wind": "_OnshoreWind", "Offshore wind": "_OffshoreWind"}


def blocks():
    """For each setup: {season: [(label, list of day_of_year, weight in days)]}, in EPM order."""
    ts = pd.read_csv(ROOT / "outputs" / "1_prepare" / "timeseries_clean.csv")
    rd = pd.read_csv(ROOT / "outputs" / "3_repdays" / "repdays.csv")
    out = {"10 rep days": {}}
    for q, g in rd.groupby("q"):
        out["10 rep days"][q] = [(f"{pd.Timestamp(r.date):%d %b}", [r.day_of_year], r.weight) for r in g.itertuples()]
    for n in (1, 2):
        rw = pd.read_csv(ROOT / f"outputs_week{n}" / "repweeks.csv")
        name = f"{n} rep week{'s' if n > 1 else ''}"
        out[name] = {}
        for q, g in rw.groupby("q"):
            lst = []
            for r in g.itertuples():
                s, e = pd.Timestamp(r.start), pd.Timestamp(r.end)
                lst.append((f"{s:%d %b}-{e:%d %b}", list(range(s.dayofyear, e.dayofyear + 1)), r.weight_days))
            out[name][q] = lst
    return ts, out


def plot(ts, setups):
    fig, axes = plt.subplots(3, 2, figsize=(15, 8.2), sharey=True)
    for c, q in enumerate(["Q1", "Q2"]):
        for r, (name, sea) in enumerate(setups.items()):
            ax = axes[r, c]
            x0 = 0
            for label, doys, w in sea[q]:
                d = ts[ts["day_of_year"].isin(doys)].sort_values(["day_of_year", "hour"])
                x = x0 + np.arange(len(d))
                for col, _, colour in SERIES:
                    ax.plot(x, d[col].to_numpy(), color=colour, lw=1.4)
                for k in range(24, len(d), 24):  # day lines inside a block
                    ax.axvline(x0 + k - 0.5, color=GRID, lw=0.6, zorder=0)
                ax.axvline(x0 - 0.5, color=INK, lw=1.2)  # block start = battery starts empty
                ax.text(x0 + len(d) / 2 - 0.5, 1.13, f"{label}\n{w:g} d", ha="center", va="bottom",
                        fontsize=7.5 if len(d) == 24 else 8.5, color=MUTED)
                x0 += len(d)
            ax.set_xlim(-0.5, 336 - 0.5)
            ax.set_ylim(0, 1.12)
            ax.set_xticks(range(0, 337, 24))
            ax.tick_params(axis="x", labelsize=7.5)
            ax.grid(axis="y", color=GRID, lw=0.6)
            n_blk = len(sea[q])
            ax.set_title(f"{q} ({'dry, Dec-Apr' if q == 'Q1' else 'wet, May-Nov'}) - {name}: {x0} h, "
                         f"{n_blk} block{'s' if n_blk > 1 else ''}", loc="left", fontsize=9.5, pad=30)
            if r == 2:
                ax.set_xlabel("Hour in EPM's time set (blocks placed end to end)")
    fig.legend(handles=[plt.Line2D([], [], color=co, lw=2) for _, _, co in SERIES]
               + [plt.Line2D([], [], color=INK, lw=1.2)],
               labels=[lb for _, lb, _ in SERIES] + ["Block start: battery starts empty (planning mode)"],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Greater Malé: the hours EPM sees in each time setup (2019 load, 2019 weather with wind scaled to "
                 "the 2015-2023 mean). Labels: dates and the days each block stands for.",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(OUT / "timeseries_compare.png", dpi=150)
    plt.close(fig)


def metrics():
    rows = []
    srcs = {"10 rep days": ("outputs_week2", "_10days"), "1 rep week": ("outputs_week1", ""),
            "2 rep weeks": ("outputs_week2", "")}
    for name, (folder, suf) in srcs.items():
        comp = pd.read_csv(ROOT / folder / "compare_with_repdays.csv")
        sea = pd.read_csv(ROOT / folder / "energy_check_by_season.csv")
        pv = pd.read_csv(ROOT / folder / "daily_pv_check.csv").set_index("check")
        ecol = f"energy_error_pct{'_10days' if suf else '_weeks'}"
        dcol = f"dc_nrmse_pct{'_10days' if suf else '_weeks'}"
        scol = f"energy_error_pct{suf}"
        for grp, pat in GROUPS.items():
            c = comp[comp["series"].str.contains(pat) & (comp["series"] != "Load_system")]
            s = sea[sea["series"].str.contains(pat) & (sea["series"] != "Load_system")]
            if grp == "Fixed PV":
                c = c[c["series"].str.endswith("_PV")]
                s = s[s["series"].str.endswith("_PV")]
            rows.append({"setup": name, "profiles": grp, "max_abs_annual_energy_error_pct": c[ecol].abs().max(),
                         "max_abs_seasonal_energy_error_pct": s[scol].abs().max(),
                         "max_duration_curve_nrmse_pct": c[dcol].max()})
        for p in ("p5", "p25", "p50"):
            rows.append({"setup": name, "profiles": f"Daily PV {p} (year {pv.loc[f'daily_PV_{p}', 'year']:.3f})",
                         "daily_pv": pv.loc[f"daily_PV_{p}", "10days" if suf else "weeks"]})
    m = pd.DataFrame(rows)
    m.round(3).to_csv(OUT / "summary_metrics.csv", index=False)
    return m


def main():
    OUT.mkdir(exist_ok=True)
    ts, setups = blocks()
    plot(ts, setups)
    print(metrics().round(2).to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
