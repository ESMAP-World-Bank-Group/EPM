"""Plots for the rep-day summary: the 10 days, and full-year vs rep-day duration curves.

    C:\\GAMS\\52\\GMSPython\\python.exe plot_summary.py [output folder] [figure folder]

Defaults: outputs/ and outputs/3_repdays/. Writes repdays_profiles.png and repdays_duration.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs"
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "3_repdays"

SERIES = [  # column, label, colour (reference categorical slots 1-3)
    ("Load_system", "System load (per unit of annual peak)", "#2a78d6"),
    ("Male_PV", "Solar PV (capacity factor)", "#eb6834"),
    ("Male_OnshoreWind", "Onshore wind (capacity factor)", "#1baf7a"),
]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    ts = pd.read_csv(OUT / "1_prepare" / "timeseries_clean.csv")
    rep = pd.read_csv(OUT / "3_repdays" / "repdays.csv")
    hours = np.arange(1, 25)

    # 1. the ten days
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.2), sharex=True, sharey=True)
    for ax, (_, r) in zip(axes.flat, rep.iterrows()):
        day = ts[ts["day_of_year"] == r["day_of_year"]].sort_values("hour")
        for col, label, colour in SERIES:
            ax.plot(hours, day[col], color=colour, lw=2, label=label)
        kind = {"max_Load": "highest load", "min_Wind": "lowest wind"}.get(r["rules"], "typical")
        date = pd.Timestamp(r["date"]).strftime("%d %b")
        ax.set_title(f"{r['q']} {r['d']}: {date}\n{kind}, weight {r['weight']} day{'s' if r['weight'] > 1 else ''}", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([1, 6, 12, 18, 24])
        ax.grid(axis="y", color=GRID, lw=0.6)
    for ax in axes[1]:
        ax.set_xlabel("hour")
    axes[0, 0].set_ylabel("Q1 Dec-Apr")
    axes[1, 0].set_ylabel("Q2 May-Nov")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "repdays_profiles.png", dpi=150)
    plt.close(fig)

    # 2. duration curves: 8760 hours vs the rep days repeated by their weights
    w = rep.set_index("day_of_year")["weight"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (col, label, colour) in zip(axes, SERIES):
        full = np.sort(ts[col].to_numpy())[::-1]
        sub = ts[ts["day_of_year"].isin(w.index)]
        vals = np.repeat(sub[col].to_numpy(), sub["day_of_year"].map(w).to_numpy())
        ax.plot(np.linspace(0, 100, len(full)), full, color=MUTED, lw=1.2, label="all 8,760 hours of 2019")
        ax.plot(np.linspace(0, 100, len(vals)), np.sort(vals)[::-1], color=colour, lw=2, label="10 rep days, weighted")
        err = 100 * (vals.mean() / full.mean() - 1)
        ax.set_title(f"{label}\nannual energy error {err:+.1f}%", fontsize=9)
        ax.set_xlabel("% of hours in the year")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.legend(frameon=False, loc="upper right", fontsize=8)
    axes[0].set_ylabel("per unit")
    fig.tight_layout()
    fig.savefig(FIG / "repdays_duration.png", dpi=150)
    plt.close(fig)
    print(f"[plot] wrote {FIG / 'repdays_profiles.png'} and {FIG / 'repdays_duration.png'}")


if __name__ == "__main__":
    main()
