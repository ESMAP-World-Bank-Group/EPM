"""The four figures every country pane opens on.

The note opened each country on whatever number its author had at hand: a coal
share here, a circular-debt figure there, a referendum result somewhere else.
Four figures asked of all seven countries can be compared; seven different ones
cannot.  They are read from the public series behind the Regional Power
Explorer, one file per country, so the same question is answered the same way
everywhere and the row is rebuilt when those series are refreshed.
"""

import io
import json
import os

# Ember publishes generation by fuel; these are the fuels that count as
# renewable in the share the row reports.
RENEWABLE = ("Hydro", "Solar", "Wind", "Bioenergy", "Other Renewables")

CREDIT = ("Ember and Our World in Data, %s &middot; access to electricity, "
          "World Bank, SE4All and IEA, %s.")


def _last(series: dict, key: str):
    """The most recent year of a block, and its values by fuel."""
    return series["years"][-1], {f: v[-1] for f, v in series[key].items()}


def _pct(part: float, whole: float) -> str:
    return "%.0f %%" % (100.0 * part / whole) if whole else "n/a"


def country(data_dir: str, code: str) -> dict:
    """Demand, capacity, renewable share and access for one country."""
    path = os.path.join(data_dir, "supply", "%s.json" % code)
    if not os.path.exists(path):
        return {}
    supply = json.load(io.open(path, encoding="utf-8"))
    gen_year, gen = _last(supply["generation"], "fuels")
    cap_year, cap = _last(supply["capacity"], "fuels")
    demand = supply["generation"]["demand"][-1]

    access = json.load(io.open(os.path.join(data_dir, "access.json"),
                               encoding="utf-8"))
    total = access["countries"].get(code) or {}

    rows = [("%.1f TWh" % (demand / 1000.0), "demand"),
            ("%.1f GW" % (sum(cap.values()) / 1000.0), "installed capacity"),
            (_pct(sum(v for f, v in gen.items() if f in RENEWABLE),
                  sum(gen.values())), "renewables, generation")]
    if total.get("total") is not None:
        rows.append(("%d %%" % total["total"], "access to electricity"))
    return {"rows": rows,
            "credit": CREDIT % (max(gen_year, cap_year), access["year"])}


def load(data_dir: str, codes) -> dict:
    """The figures of every country the folder holds, by country code."""
    if not data_dir:
        return {}
    out = {}
    for code in codes:
        one = country(data_dir, code)
        if one:
            out[code] = one
    return out


def row(figures: dict) -> str:
    """The key-figure row of a country pane, in the note's own markup."""
    cards = ['<div class="kpi"><div class="kpi-v">%s</div>'
             '<div class="kpi-l">%s</div></div>' % (value, label)
             for value, label in figures["rows"]]
    return ('<div class="kpirow">%s</div>'
            '<div class="small muted kcred">%s</div>'
            % ("".join(cards), figures["credit"]))
