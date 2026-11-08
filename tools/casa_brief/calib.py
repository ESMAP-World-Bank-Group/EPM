"""Tab IV: how much of the measured year the 360 blocks still carry.

Everything on this tab is read from what the build already wrote --
data_build/extracted/review_metrics.json for the scores,
data_build/extracted/demand_report.csv for the days those blocks actually are,
data_build/mappings/seasons_months.csv for the cut of the year -- so the tab
cannot say anything the model does not do. Nothing about CASA is written here:
the zones, the seasons and the technologies all come out of those files.

The reduction is scored on two questions that a single number always confuses.
VALUE asks how much, SHAPE how those levels are spread with the hour thrown
away, TIMING at what hour of the day. A reduction can pass two and fail the
third, so the three are never averaged into one number.
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data_build"))

import docs as D   # noqa: E402

REAL = "#c0682a"      # the measured year
MODEL = "#1E6DB8"     # what the blocks rebuild of it

# What a score has to be worth to earn each word. Value is read off the energy
# error, timing off the correlation of the mean day; the pair is graded by the
# weaker of the two, because a reduction is only as good as its worst half.
GOOD_E, FAIR_E = 0.02, 0.05
GOOD_C, FAIR_C = 0.95, 0.80

LEVELS = [("Faithful", "#2f9e44"), ("Fair", "#e8920c"), ("Weak", "#d6453a")]


def _rank(energy: float, corr: float) -> int:
    """0 faithful, 1 fair, 2 weak -- the worse of the value and timing ranks."""
    e = 0 if abs(energy) <= GOOD_E else (1 if abs(energy) <= FAIR_E else 2)
    c = 0 if corr >= GOOD_C else (1 if corr >= FAIR_C else 2)
    return max(e, c)


def _level(energy: float, corr: float) -> str:
    word, col = LEVELS[_rank(energy, corr)]
    return '<span class="lvl" style="color:%s">%s</span>' % (col, word)


def pct(x, digits=1, sign=True):
    """A fraction as a percentage, signed when the sign carries meaning."""
    fmt = "%+." + str(digits) + "f%%" if sign else "%." + str(digits) + "f%%"
    return fmt % (100.0 * x)


def tail(pair):
    """A duration-curve quantile as an error: what the blocks make of it."""
    real, model = pair[0], pair[1]
    return (model / real - 1.0) if abs(real) > 1e-9 else 0.0


def med(values):
    v = sorted(values)
    n = len(v)
    if not n:
        return 0.0
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


# -- the little charts -------------------------------------------------------

W, H, PAD = 190.0, 54.0, 4.0


def spark(measured, model, floor_zero=True):
    """Two series over the same axis: the measured one filled, the model on top.

    The frame is the one the calibration review uses, 190 by 54, and the scale
    is common to both series so the eye compares levels and not shapes alone.
    """
    lo = min(min(measured), min(model))
    hi = max(max(measured), max(model))
    if floor_zero:
        lo = min(lo, 0.0)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    n = max(len(measured), 2)

    def pts(series):
        step = (W - 2 * PAD) / (len(series) - 1)
        return " ".join(
            "%.1f,%.1f" % (PAD + i * step,
                           H - PAD - (v - lo) * (H - 2 * PAD) / (hi - lo))
            for i, v in enumerate(series))

    area = "%.1f,%.1f %s %.1f,%.1f" % (PAD, H - PAD, pts(measured), W - PAD,
                                       H - PAD)
    return ('<svg class="sk" viewBox="0 0 %g %g" role="img">'
            '<polygon points="%s" fill="%s" opacity=".10"/>'
            '<polyline points="%s" fill="none" stroke="%s" stroke-width="1.3"/>'
            '<polyline points="%s" fill="none" stroke="%s" stroke-width="1.3"/>'
            "</svg>"
            % (W, H, area, REAL, pts(measured), REAL, pts(model), MODEL))


def card(title, sub, svg, caption):
    return ('<div class="skc"><div class="skt">%s<span class="sksub">%s</span>'
            '</div>%s<div class="skcap">%s</div></div>'
            % (D.h(title), D.h(sub), svg, caption))


def key_line():
    return ('<div class="skkey"><span><i style="background:%s"></i>measured year'
            '</span><span><i style="background:%s"></i>the 360 blocks, replayed'
            "</span></div>" % (REAL, MODEL))


# -- what the build wrote ----------------------------------------------------

MONTH = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read(build_dir):
    """The three files this tab is made of, and nothing else."""
    ex = os.path.join(build_dir, "extracted")
    with open(os.path.join(ex, "review_metrics.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)
    return (metrics,
            _rows(os.path.join(ex, "demand_report.csv")),
            _rows(os.path.join(build_dir, "mappings", "seasons_months.csv")))


def _date(text):
    """The m/d the build wrote, read back as a day a person can place."""
    part = str(text or "").split("/")
    if len(part) != 2:
        return str(text or "")
    try:
        m, d = int(part[0]), int(part[1])
    except ValueError:
        return str(text)
    return "%d %s" % (d, MONTH[m]) if 1 <= m <= 12 else str(text)


def _months(text):
    """A run of month numbers as a span: 12,1,2 reads December to February."""
    nums = [int(n) for n in str(text or "").split(",") if n.strip().isdigit()]
    if not nums:
        return ""
    if len(nums) == 1:
        return MONTH[nums[0]]
    return "%s&ndash;%s" % (MONTH[nums[0]], MONTH[nums[-1]])


# -- the reduction -----------------------------------------------------------

def sizing(metrics, days, seasons):
    """Which real days the model runs on, and how many days each one carries."""
    by_season = {}
    for r in days:
        by_season.setdefault(r["q"], {})[r["d"]] = r
    slots = sorted({r["d"] for r in days})
    order = [r["season"] for r in seasons] or sorted(by_season)

    head = "".join("<th>%s</th>" % D.h(s) for s in slots)
    out = ['<table class="rd"><tr><th>Season</th><th>Months</th>'
           "%s<th class=\"num\">Days</th></tr>" % head]
    for s in order:
        row = by_season.get(s, {})
        meta = next((m for m in seasons if m["season"] == s), {})
        cells = []
        for slot in slots:
            r = row.get(slot)
            if not r:
                cells.append("<td></td>")
                continue
            peak = "peak" in (r.get("kind") or "")
            cells.append('<td><span class="rdd">%s</span>'
                         '<span class="rdk">%s &middot; %s d</span></td>'
                         % (D.h(_date(r.get("date"))),
                            "peak" if peak else "median",
                            D.h(r.get("days_stood_for"))))
        total = sum(float(row[k]["days_stood_for"]) for k in row)
        out.append("<tr><td><b>%s</b></td><td>%s</td>%s"
                   '<td class="num">%d</td></tr>'
                   % (D.h(s), _months(meta.get("months")), "".join(cells),
                      round(total)))
    out.append("</table>")
    return "".join(out)


# Each metric as it is actually computed, one card each: the name, the formula,
# the one thing it reads, and what it has to be worth. Nothing here is prose for
# its own sake -- a reader meeting NRMSE in a table below should be able to come
# up here and leave knowing exactly what was divided by what.
def band_pct():
    """The value bands as words, written off the constants that apply them."""
    return ("faithful &le; %s &middot; fair &le; %s"
            % (pct(GOOD_E, 0, False), pct(FAIR_E, 0, False)))


def band_corr():
    """The same, for the one metric graded on a correlation."""
    return "faithful &ge; %.2f &middot; fair &ge; %.2f" % (GOOD_C, FAIR_C)


# Six metrics, each with the band it is read on. Only the first and the fifth
# set the grade; the three in between are reported on the same band so the eye
# can compare them, and the last is the reading of the two that count.
GLOSS = [
    ("Energy error", "VALUE",
     "mean(model) &divide; mean(measured) &minus; 1",
     "The energy of the whole year. Both means are weighted, so a block counts "
     "for the number of days it stands for.",
     band_pct() + " &middot; sets the value half"),
    ("Duration-curve error", "SHAPE",
     "rms(model &minus; measured at 13 quantiles) &divide; "
     "(max &minus; min of measured)",
     "The duration curve sorts the year high to low and throws the hour away. "
     "This is how far the two curves run apart, as a share of the measured "
     "range. A range and not a mean, because solar sits at zero half "
     "the time.",
     band_pct() + ", read on the range"),
    ("P05 / P50 / P95", "SHAPE",
     "the value exceeded 5% / 50% / 95% of the time",
     "Three named points of that same sorted curve: the high end, the middle, "
     "the low end. Each is reported as model &divide; measured &minus; 1.",
     band_pct() + " &middot; read point by point"),
    ("Peak error", "VALUE",
     "max(model) &divide; max(measured) &minus; 1",
     "The extreme, and what the reserve is sized on: the model takes a "
     "maximum over every block it holds.",
     band_pct() + " &middot; nil for demand by construction"),
    ("Diurnal correlation", "TIMING",
     "Pearson(mean 24 h day of each side)",
     "Each series folded onto 24 points, one per hour of the day. The only "
     "metric that uses the hour of day.",
     band_corr() + " &middot; sets the timing half"),
    ("Level", "VERDICT",
     "the worse of the two grades",
     "Not from the pipeline, added here: the energy error grades the value, "
     "the correlation grades the timing, and the pair takes the weaker. The "
     "three curve metrics are reported, not graded.",
     "faithful, fair or weak: the weaker of the two halves"),
]


# What each family looks at, said once so every chip below is self-explaining.
FAMILIES = [("value", "how much energy, and how high the extreme"),
            ("shape", "how those levels are spread over the year, the hour discarded"),
            ("timing", "at what hour of the day it happens"),
            ("verdict", "a reading of the two above, not a measurement")]


def glossary():
    """The metrics as small defined boxes, ahead of the first table using them."""
    out = ['<div class="deflead">%s</div>' % "".join(
        '<div class="dfi"><span class="fam f-%s">%s</span>%s</div>'
        % (f, f.capitalize(), what)
        for f, what in FAMILIES)]
    out.append('<div class="defs">')
    for name, fam, formula, reads, note in GLOSS:
        out.append('<div class="def"><div class="deft">%s'
                   '<span class="fam f-%s">%s</span></div>'
                   '<div class="deff">%s</div><div class="defx">%s</div>'
                   '<div class="defn">%s</div></div>'
                   % (name, fam.lower(), fam.capitalize(), formula,
                      reads, note))
    out.append("</div>")
    return "".join(out)


# -- the three technologies --------------------------------------------------

def _order(names, zmap):
    """Zones grouped by the country they belong to, so the eye can find one."""
    return sorted(names, key=lambda z: (zmap.get(z, "ZZ"), z))


def summary(metrics):
    """One line per technology: the median score and the worst one behind it."""
    fams = [("Demand", metrics.get("demand") or {},
             "DeCA metered hourly, per unit of each zone's own peak"),
            ("Solar PV", (metrics.get("vre") or {}).get("PV") or {},
             "the rescaled Renewables.ninja hourly year"),
            ("Wind", (metrics.get("vre") or {}).get("WT") or {},
             "the rescaled Renewables.ninja hourly year")]
    out = ['<table class="sum"><tr><th>Series</th><th>Compared with</th>'
           '<th class="num">Zones</th><th class="num">Energy err. '
           'med. (worst)</th><th class="num">Curve err. med.</th>'
           '<th class="num">Diurnal corr. med. (worst)</th>'
           "<th>Verdict</th></tr>"]
    for name, zones, against in fams:
        if not zones:
            continue
        en = [z["energy_error"] for z in zones.values()]
        nr = [z["ldc_nrmse"] for z in zones.values()]
        co = [z["diurnal_corr"] for z in zones.values()]
        worst_e = max(en, key=abs)
        out.append("<tr><td><b>%s</b></td><td>%s</td>"
                   '<td class="num">%d</td>'
                   '<td class="num">%s <span class="muted">(%s)</span></td>'
                   '<td class="num">%s</td>'
                   '<td class="num">%.2f <span class="muted">(%.2f)</span></td>'
                   "<td>%s</td></tr>"
                   % (name, against, len(zones),
                      pct(med([abs(v) for v in en]), 1, False), pct(worst_e),
                      pct(med(nr), 1, False), med(co), min(co),
                      _level(med([abs(v) for v in en]), med(co))))
    out.append("</table>")
    return "".join(out)


def demand_block(metrics, zmap):
    zones = metrics.get("demand") or {}
    names = _order(zones, zmap)
    out = ['<table class="det"><tr><th>Zone</th><th class="num">Energy err.'
           '</th><th class="num">P05 err. (high)</th>'
           '<th class="num">Curve err.</th>'
           '<th class="num">Diurnal corr.</th><th>Level</th></tr>']
    for z in names:
        m = zones[z]
        out.append('<tr><td><b>%s</b> <span class="muted">%s</span></td>'
                   '<td class="num">%s</td><td class="num">%s</td>'
                   '<td class="num">%s</td><td class="num">%.3f</td>'
                   "<td>%s</td></tr>"
                   % (D.h(z), D.h(zmap.get(z, "")), pct(m["energy_error"]),
                      pct(tail(m["p05"])), pct(m["ldc_nrmse"], 1, False),
                      m["diurnal_corr"],
                      _level(m["energy_error"], m["diurnal_corr"])))
    out.append("</table>")

    cards = []
    for z in names:
        m = zones[z]
        cards.append(card(z, zmap.get(z, ""),
                          spark(m["measured_ldc"], m["model_ldc"], False),
                          "NRMSE %s &middot; energy %s &middot; corr %.3f"
                          % (pct(m["ldc_nrmse"], 1, False),
                             pct(m["energy_error"]), m["diurnal_corr"])))
    return ("".join(out) +
            '<p class="small muted">The peak is exact by construction: d1 is '
            "the peak day and the profile is normalised to it.</p>"
            '<div class="subh">Load-duration curve, measured against the '
            "blocks replayed, in per unit of the zone peak</div>" + key_line() +
            '<div class="skrow">%s</div>' % "".join(cards))


def vre_block(metrics, zmap, tech, what):
    zones = (metrics.get("vre") or {}).get(tech) or {}
    names = _order(zones, zmap)
    out = ['<table class="det"><tr><th>Zone</th><th class="num">Measured mean '
           'CF</th><th class="num">Energy err.</th>'
           '<th class="num">Peak err.</th><th class="num">Curve err.</th>'
           '<th class="num">Diurnal corr.</th><th>Level</th></tr>']
    for z in names:
        m = zones[z]
        out.append('<tr><td><b>%s</b> <span class="muted">%s</span></td>'
                   '<td class="num">%.3f</td><td class="num">%s</td>'
                   '<td class="num">%s</td><td class="num">%s</td>'
                   '<td class="num">%.2f</td>'
                   "<td>%s</td></tr>"
                   % (D.h(z), D.h(zmap.get(z, "")), m["measured_mean"],
                      pct(m["energy_error"]), pct(m["peak_error"]),
                      pct(m["ldc_nrmse"], 1, False),
                      m["diurnal_corr"],
                      _level(m["energy_error"], m["diurnal_corr"])))
    out.append("</table>")

    cards = []
    for z in names:
        m = zones[z]
        cards.append(card(z, zmap.get(z, ""),
                          spark(m["measured_day"], m["model_day"]),
                          "corr %.2f &middot; energy %s &middot; CF %.3f"
                          % (m["diurnal_corr"], pct(m["energy_error"]),
                             m["measured_mean"])))
    return ("".join(out) +
            '<div class="subh">Mean day, %s</div>' % what + key_line() +
            '<div class="skrow">%s</div>' % "".join(cards))


# -- how the days are chosen -------------------------------------------------

# The weather year the renewable series were fetched for. It is stated in the
# source table of the build config rather than in any file this tab reads, so
# it is written here; every count below is read off the deployments.
WEATHER_YEAR = "2022"
LOAD_YEARS = "2021&ndash;22"

# The reference deployment is this one with the study year appended, which is
# how the rest of the build names it. The 2020 column is dropped when absent.
LEGACY_SUFFIX = "_2020"

# Days a season worth aiming for: one peak day kept out of the clustering and
# four clustered. It is a judgement rather than a measurement, so it sits here
# alone and every sentence that quotes it reads it from here.
TARGET_DAYS = 5

WORD = ["no", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
        "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def num(n, cap=False):
    """Small counts as words, larger ones as figures: a sentence reads better."""
    if 0 <= int(n) < len(WORD):
        w = WORD[int(n)]
        return w[0].upper() + w[1:] if cap else w
    return "%d" % int(n)


def _sourcing(build_dir):
    """The counts this block quotes, read off the mappings the build wrote."""
    zones = [r for r in _rows(os.path.join(build_dir, "mappings",
                                           "zones_demand.csv"))
             if (r.get("scope") or "").strip() == "model"]
    own = [r for r in zones if (r.get("method") or "").strip() != "LEGACY"]
    legacy = [r for r in zones if (r.get("method") or "").strip() == "LEGACY"]
    hydro = _rows(os.path.join(build_dir, "mappings", "hydro_plants.csv"))
    recent = [r for r in hydro
              if (r.get("method") or "").strip().startswith("deca")]
    where = {}
    for r in legacy:
        k = (r.get("country") or "").strip()
        where[k] = where.get(k, 0) + 1
    return {"zones": len(zones), "own": len(own), "legacy": len(legacy),
            "legacy_where": where,
            "hydro": len(hydro), "hydro_recent": len(recent),
            "hydro_2020": len(hydro) - len(recent)}


# Where a country code is turned into a name. The keys are tried in order,
# so the same code serves any boundary file that carries one of them.
CODE_KEYS = ("WB_A3", "ISO_A3", "ADM0_A3")
NAME_KEYS = ("WB_NAME", "ADMIN", "NAME")


def _names(countries):
    """Country code to country name, off the file the maps are drawn from."""
    if not countries or not os.path.isfile(countries):
        return {}
    with open(countries, encoding="utf-8") as fh:
        geo = json.load(fh)
    out = {}
    for f in geo.get("features") or []:
        prop = f.get("properties") or {}
        code = next((prop[k] for k in CODE_KEYS if prop.get(k)), None)
        name = next((prop[k] for k in NAME_KEYS if prop.get(k)), None)
        if code and name:
            out[str(code).strip()] = str(name).strip()
    return out


def _legacy_day(deployment):
    """The time structure of the 2020 model, counted off its own pHours.

    Nothing is written down: the seasons, the blocks, the width of each slice
    and the size of the peak season all come out of the file. Returns None when
    the reference deployment is not beside this one, and the column that reads
    it is then left out rather than guessed at.
    """
    _, rows = D.read_csv(os.path.join(D.ROOT, deployment + LEGACY_SUFFIX,
                                      "pHours.csv"))
    seasons, hours, blocks, widths = [], {}, 0, []
    for r in rows:
        if not r or not r[0].strip():
            continue
        vals = [float(v) for v in r[2:] if v.strip()]
        if not vals:
            continue
        q, total = r[0].strip(), sum(vals)
        seasons.append(q)
        hours[q] = total
        blocks += len(vals)
        # a season made of whole days is the one that shows the day its shape
        if not widths and total % 24 == 0:
            per = [v / (total / 24.0) for v in vals]
            if all(abs(x - round(x)) < 1e-6 for x in per):
                widths = [int(round(x)) for x in per]
    if not seasons:
        return None
    peak = min(hours, key=hours.get)
    return {"seasons": len(set(seasons)), "blocks": blocks, "widths": widths,
            "peak_h": int(round(hours[peak])),
            "long_days": int(round(max(hours.values()) / 24.0))}


def method(metrics, seasons, build_dir, deployment, names,
           nseason, nday, nblock):
    """The same questions asked of three models: 2020, today, and with the data.

    The last column is not a wish list. Every line of it is one step of the same
    chain: the missing hourly load unlocks the joint choice of days, which is
    what makes raising the day count worth anything.
    """
    c = _sourcing(build_dir)
    g = _legacy_day(deployment)
    wt = len([v for v in (metrics.get("vre_uncovered") or [])
              if v.strip().endswith("WT")])
    span = " &middot; ".join(
        "%s (%s)" % (_months(s.get("months")), (s.get("season") or "").strip())
        for s in seasons)
    where = ", ".join("%s (%s)" % (names.get(k, k), num(v)) for k, v
                      in sorted(c["legacy_where"].items(), key=lambda kv: -kv[1]))

    rows = [
        ("Seasons",
         "%s, four long and a fifth of %d hours. Longest season %d days."
         % (num(g["seasons"], True), g["peak_h"], g["long_days"]) if g else "",
         "%s, cut on months rather than quarters: %s."
         % (num(nseason, True), span),
         "Unchanged."),
        ("Days a season",
         "One, made of %s slices of unequal width (%s hours), the same shape "
         "every day. %d blocks."
         % (num(len(g["widths"])), ", ".join(str(w) for w in g["widths"]),
            g["blocks"]) if g else "",
         "Three: one peak day (d1), two ordinary (d2, d3). %d &times; %d "
         "&times; 24 = %d blocks." % (nseason, nday, nblock),
         "%s a season, one peak plus four clustered: %d blocks, %.1f&times; "
         "today."
         % (num(TARGET_DAYS, True), nseason * TARGET_DAYS * 24,
            (nseason * TARGET_DAYS * 24.0) / nblock)),
        ("Selection",
         "None. Time slices, not calendar days; widths read off pHours.",
         "d1 is the peak day of the season. d2 and d3 are the medoids of its "
         "two energy halves, weighted so that season length and season energy "
         "come out exact. All three are real calendar days. The split reads "
         "demand only.",
         "Load, solar, wind and run-of-river read together, duration curves "
         "reproduced band by band, slots kept for extreme days. Days and "
         "weights come out of the same fit."),
        ("Zones concerned",
         "One time structure for the whole model; levels differ, the shape is "
         "shared.",
         "%s of %s zones have a measured hourly load and choose the days, each "
         "counted against its own maximum. The other %s carry the 2020 shape, "
         "six flat steps a day: %s."
         % (num(c["own"], True), num(c["zones"]), num(c["legacy"]), where),
         "All %s. The Pakistani generation plan carries an hourly series; "
         "nothing identified for Afghanistan." % num(c["zones"])),
        ("Solar and wind",
         "One profile per zone and season, on the same slices.",
         "Weather year %s, each block on the calendar day it stands for. Solar "
         "at the zone centre, wind at the windiest site the atlas finds "
         "nearby. %s wind series have no such site and keep the 2020 flat day."
         % (WEATHER_YEAR, num(wt, True)),
         "A mesoscale wind year for those %s, and one year on both sides: %s "
         "weather against %s load today."
         % (num(wt), WEATHER_YEAR, LOAD_YEARS)),
        ("Hydro",
         "One availability per season and per plant; %d of %d units still "
         "carry it." % (c["hydro_2020"], c["hydro"]),
         "No day: one availability per season and per plant. %d of %d units "
         "from the recent regional study, %d on the 2020 shape."
         % (c["hydro_recent"], c["hydro"], c["hydro_2020"]),
         "Several hydrology years instead of one."),
    ]

    out = ['<table class="mth"><tr><th></th>']
    if g:
        out.append('<th class="past">The 2020 model</th>')
    out.append('<th>Currently</th><th class="want">Ideally</th></tr>')
    for label, past, today, want in rows:
        out.append('<tr><td class="mthl">%s</td>' % label)
        if g:
            out.append('<td class="past">%s</td>' % past)
        out.append('<td>%s</td><td class="want">%s</td></tr>' % (today, want))
    out.append("</table>")
    return "".join(out)


# -- the tab -----------------------------------------------------------------

def tab(config_path: str, deployment: str, countries: str = "") -> str:
    """The whole tab, built from what the data phase already wrote to disk."""
    build_dir = os.path.dirname(os.path.abspath(config_path))
    metrics, days, seasons = read(build_dir)
    zmap = D.perimeter(deployment)

    blocks = metrics.get("blocks") or {}
    nseason = len({k.split("/")[0] for k in blocks})
    nday = len({k.split("/")[1] for k in blocks if "/" in k})
    nblock = len(blocks) * 24

    # the block count and the compression are stated by the method table below,
    # so the tab opens on the table rather than on a row of cards repeating it
    a = ['<section class="tab" id="t4">']
    a.append('<h4 class="mh">Selection of representative days</h4>')
    a.append(method(metrics, seasons, build_dir, deployment,
                    _names(countries), nseason, nday, nblock))
    a.append('<div class="subh">The days themselves</div>')
    a.append(sizing(metrics, days, seasons))

    a.append('<h4 class="mh">What is measured</h4>')
    a.append(glossary())

    a.append('<h4 class="mh">Summary by technology</h4>')
    a.append('<p class="warn">These scores measure the step from 8,760 hours '
             "to %d blocks, not the quality of the input. The %s zones that "
             "read the 2020 model are not scored.</p>"
             % (nblock, num(_sourcing(build_dir)["legacy"])))
    a.append(summary(metrics))

    a.append('<h4 class="mh">Demand</h4>')
    a.append(demand_block(metrics, zmap))

    a.append('<h4 class="mh">Solar PV</h4>')
    a.append(vre_block(metrics, zmap, "PV",
                       "the solar cycle is deterministic, and the blocks keep "
                       "it"))

    a.append('<h4 class="mh">Wind</h4>')
    a.append(vre_block(metrics, zmap, "WT",
                       "wind is synoptic, not diurnal: this is where three days "
                       "a season shows"))

    a.append("</section>")
    return "".join(a)
