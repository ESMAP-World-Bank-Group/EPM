# -*- coding: utf-8 -*-
"""Extract annual demand from the DeCA V5.1 assumption books into the EPM shape.

    python data_build/extract_demand.py [--deca FOLDER] [--scenario Reference]

Produces three files in data_build/extracted/:

    deca_demand_hourly.csv     hourly series aggregated to EPM zones (intermediate)
    deca_demand_annual.csv     energy and peak by country, both scenarios (audit)
    pDemandForecast.csv        the EPM resource, taken as is by the build

Method, in three steps.

1. Demand Evolution gives energy (GWh) and peak (MW) BY COUNTRY, 2023-2060, in two
   scenarios. No extrapolation is needed: the 2026-2050 horizon is fully covered.

2. Demand Profile gives 8760 hours per region. From it we derive, for each EPM
   zone, its energy share and its own peak. The intra-country split is therefore
   the one of the profile base year and stays constant over time: DeCA provides no
   regional trajectory.

3. Zonal energy = country energy x share. Zonal peak = the zone peak in the
   profile, rescaled by the growth of the country peak. We go through the
   coincidence factor observed in the profile, so that the zonal peak stays
   NON-COINCIDENT, which is what generate_demand.gms expects: it multiplies the
   normalised zone profile by that peak.

A zone whose mapping row carries scope=excluded is served by the model perimeter,
not by the data: it still takes its share of the national energy and of the national
peak, so the zones that stay keep their true weight, but it is not written out. This
is how West Kazakhstan leaves the model without its load being pushed back onto the
North and the South.

Before step 3 the hourly series are corrected, in this order. A zone named in
mappings/demand_hourly_sources.csv takes the metered series of its utility in place of
the DeCA profile (Kyrgyzstan, NESK 2025, read under --shared). Every 8760 h series is
cleared of its metering faults (despike). A country named in
mappings/demand_monthly_shapes.csv has its months brought to the stated monthly
energy (Tajikistan, the MEWR latent demand, unserved energy included, whose winter
the DeCA 2021 series does not show). Last, after deca_demand_hourly.csv is written as
measured, a book named in mappings/demand_zone_split.csv has its zones weighted to the
consumption its utility observed by zone, one factor per zone, and the book keeps its
total (Kazakhstan since v11f, November 2026: KEGOC 2025, North 60.6, South 24.6 and
West 14.8 percent, against 64.4, 22.7 and 12.9 in the DeCA profile, which left the
North 4.7 TWh too heavy in 2026 and the South 2.3 too light). Where the book also
states each zone's demand at the hour of the national peak, each series is then
stretched about its mean to that observed peak-hour ratio, energy and hour order kept
(Kazakhstan since v11g: KEGOC, 27 December 2025 at 18:00, North 10,645, South 4,403
and West 2,492 MW; the DeCA South stood 1.351 times its mean at that hour, KEGOC
measured 1.259, and the South's own peak came out 4,967 MW in 2026).

The level of the DeCA countries can also be restated, country by country, in
mappings/demand_calibration.csv (series mode): the profile then gives the zonal split
and, where the source states no peak, the peak through its load factor.

Afghanistan and Pakistan have no DeCA source. They are carried over from the 2020
model pDemandData, extended at their own growth rate, and then brought to a stated
level by mappings/demand_calibration.csv: Afghanistan scaled to the Ember 2024 demand,
Pakistan put on the IGCEP 2025-35 trajectory, split over its three zones by the 2020
shares. What that step did is in extracted/demand_calibration_report.csv.
"""

import argparse
import collections
import csv
import glob
import io
import os
import sys

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_DECA = os.path.join(os.path.dirname(REPO), "data_collection", "Mercados")

HEADER_ROW = 9          # DeCA books carry an 8-row title block
FIRST_DATA_ROW = 10


# ── Reading the books ─────────────────────────────────────────────────────────

def workbook(deca_dir, code):
    hits = glob.glob(os.path.join(deca_dir, "*{}_V5.1_Clean.xlsx".format(code)))
    if not hits:
        raise IOError("DeCA book not found for {} in {}".format(code, deca_dir))
    return openpyxl.load_workbook(hits[0], read_only=True, data_only=True)


def header_index(ws):
    hdr = next(ws.iter_rows(min_row=HEADER_ROW, max_row=HEADER_ROW, values_only=True))
    return {str(c).strip(): i for i, c in enumerate(hdr) if c not in (None, "")}


def read_profile(ws, columns):
    """Requested hourly series. The hour-index column filters the rows.

    The books carry total rows underneath the table (UZ row 8770 holds 76.7 TWh in
    the Central column): requiring a numeric hour index drops them cleanly, without
    hard-coding a row count.
    """
    idx = header_index(ws)
    hour_col = next(i for name, i in idx.items() if name.lower().replace(" ", "") in
                    ("year-hour", "hour-year"))
    missing = [c for c in columns if c not in idx]
    if missing:
        raise KeyError("columns missing from the profile: {} (available: {})"
                       .format(missing, sorted(idx)))
    out = {c: [] for c in columns}
    for row in ws.iter_rows(min_row=FIRST_DATA_ROW, values_only=True):
        if not isinstance(row[hour_col], (int, float)):
            continue
        for c in columns:
            v = row[idx[c]]
            out[c].append(float(v) if isinstance(v, (int, float)) else 0.0)
    return out


def read_evolution(ws):
    """{(scenario, 'Energy'|'Peak'): {year: value}}.

    The five books do not lay the block out the same way: KZ and TM prefix the row
    with the country code, KG, TJ and UZ do not; the labels carry footnote
    asterisks. So blocks are located by their unit, GWh or MW, and the scenario by
    the words Reference or Net Zero present in the row.
    """
    years, out = None, {}
    for row in ws.iter_rows(min_row=HEADER_ROW, values_only=True):
        cells = list(row)
        nums = [(i, c) for i, c in enumerate(cells)
                if isinstance(c, (int, float)) and 2000 < c < 2100 and float(c).is_integer()]
        labels = " ".join(str(c) for c in cells if isinstance(c, str))

        # header row of a block: a run of years
        if len(nums) >= 20:
            years = {i: int(c) for i, c in nums}
            continue
        if years is None:
            continue

        unit = "Energy" if " GWh" in " " + labels else ("Peak" if " MW" in " " + labels else None)
        if unit is None:
            continue
        scen = "Net Zero" if "net zero" in labels.lower() else (
               "Reference" if "reference" in labels.lower() else None)
        if scen is None:
            continue
        series = {y: float(cells[i]) for i, y in years.items()
                  if isinstance(cells[i], (int, float))}
        if series:
            out[(scen, unit)] = series
    return out


# ── Carrying Afghanistan / Pakistan over from the 2020 model ──────────────────

def legacy_demand(ref_dir):
    """Energy (GWh) and peak (MW) per zone and year, read from the 2020 model."""
    hours = {}
    with io.open(os.path.join(ref_dir, "pHours.csv"), encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        for r in rd:                       # q, d, then one column per time block
            for i, v in enumerate(r[2:], 2):
                if v not in ("", None):
                    hours[(r[0], r[1], hdr[i])] = float(v)

    energy = collections.defaultdict(float)
    peak = collections.defaultdict(float)
    with io.open(os.path.join(ref_dir, "load", "pDemandData.csv"),
                 encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        hdr = next(rd)                     # z, q, d, y, then one column per block
        for r in rd:
            z, q, d, y = r[0], r[1], r[2], int(float(r[3]))
            for i, v in enumerate(r[4:], 4):
                if v in ("", None):
                    continue
                mw = float(v)
                energy[(z, y)] += mw * hours.get((q, d, hdr[i]), 0.0) / 1e3
                peak[(z, y)] = max(peak[(z, y)], mw)
    return energy, peak


def in_model(m):
    """A zone is written out unless its mapping row marks it as out of perimeter."""
    return str(m.get("scope", "")).strip().lower() != "excluded"


def extend(series, years):
    """Fill a series on the model years.

    A year between two stated years is interpolated at the compound rate between them,
    which is how the published trajectories are built (the Rogun CBA states one year in
    five); a year past the last is extended at the compound rate of the last five
    years; a year before the first takes the first value.
    """
    known = sorted(series)
    if not known:
        return {y: 0.0 for y in years}
    last, first = known[-1], known[max(0, len(known) - 6)]
    span = last - first
    rate = ((series[last] / series[first]) ** (1.0 / span) - 1.0) if span and series[first] else 0.0
    out = {}
    for y in years:
        if y in series:
            out[y] = series[y]
        elif y < known[0]:
            out[y] = series[known[0]]
        elif y > last:
            out[y] = series[last] * (1.0 + rate) ** (y - last)
        else:
            lo = max(k for k in known if k < y)
            hi = min(k for k in known if k > y)
            out[y] = series[lo] * (series[hi] / series[lo]) ** (float(y - lo) / (hi - lo))
    return out


# ── Hourly series: observed replacements, cleaning, monthly shape ─────────────

MONTH_LENGTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MONTH_OF_HOUR = [m for m, n in enumerate(MONTH_LENGTH, 1) for _ in range(24 * n)]


def read_csv_dicts(path):
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        return [r for r in csv.DictReader(fh) if any((v or "").strip() for v in r.values())]


def observed_hourly(path, shared):
    """zone -> 8760 MW, read from the metered series named in demand_hourly_sources.csv.

    Each row names a workbook relative to --shared (the CASA team shared folder), the
    sheet, and the first data row; a data row holds the date in its first column and
    the 24 hourly values after it. A series that does not come to 8760 hours is
    refused: the calendar of the model is a 365 day year.
    """
    rows = read_csv_dicts(path) if os.path.exists(path) else []
    if rows and not shared:
        raise SystemExit("demand_hourly_sources.csv names {} zone(s); pass --shared, the "
                         "CASA team shared folder".format(len(rows)))
    out = {}
    for r in rows:
        z = r["z"].strip()
        wb = openpyxl.load_workbook(os.path.join(shared, r["file"].strip()),
                                    read_only=True, data_only=True)
        ws = wb[r["sheet"].strip()]
        values = []
        for row in ws.iter_rows(min_row=int(r["first_row"]), values_only=True):
            if row[0] is None:
                continue
            hours = [float(v) for v in row[1:25] if isinstance(v, (int, float))]
            if len(hours) != 24:
                raise ValueError("{}: a day of {} hours in {}".format(z, len(hours), r["file"]))
            values += hours
        wb.close()
        if len(values) != 8760:
            raise ValueError("{}: {} hours in {}, not 8760".format(z, len(values), r["file"]))
        out[z] = values
    return out, rows


def despike(series, low=0.5, high=1.6, half_window=7, jump=1.25):
    """Replace the hours a metering fault left in a series. Returns the hours replaced.

    An hour is a fault when it falls below half, or above 1.6 times, the median of the
    same hour of the day over the fifteen days around it: the DeCA Tajik series carries
    a whole night at 30 MW on 26 October in the North and single hours at zero or a
    tenth of the load in both zones. The same test catches the blackout of 25 January
    2022 in the Uzbek and South Kazakh series, fifteen hours at an eighth of the load:
    supply that was lost, not demand that was absent. Such an hour can become the
    trough or the crest of a representative day, so it is replaced by that median.

    An hour is also a fault when it stands more than 1.25 times above both its
    neighbours, or as far below both: a load does not jump a quarter for one hour and
    come back. The DeCA South Tajik series holds 3,023 MW at hour 7794 between 1,995 and
    2,331, 1.3 times its median and 15 % above the next highest hour of the year, which
    made it the peak of the zone and, through the load factor, of the forecast.
    """
    fixed = []
    clean = list(series)
    n = len(series)
    for h in range(n):
        nb = sorted(series[k] for k in range(h % 24, n, 24)
                    if k != h and abs(k - h) <= half_window * 24)
        med = nb[len(nb) // 2]
        prev, nxt = series[h - 1], series[(h + 1) % n]
        isolated = (series[h] > jump * max(prev, nxt)
                    or series[h] * jump < min(prev, nxt))
        if series[h] < low * med or series[h] > high * med or isolated:
            clean[h] = med
            fixed.append(h)
    series[:] = clean
    return fixed


def monthly_reshape(hourly, zones, monthly):
    """Bring the months of a country's hourly series to a stated monthly shape.

    Every hour of month m, in every zone of the country, is multiplied by one factor,
    the stated share of m in the year over the share the series gives it; the annual
    energy, the split between zones and the shape inside each month stay. Returns the
    twelve factors.
    """
    total = [sum(hourly[z][h] for z in zones for h in range(8760) if MONTH_OF_HOUR[h] == m)
             for m in range(1, 13)]
    grand, target = sum(total), sum(monthly)
    factors = [(monthly[m] / target) / (total[m] / grand) for m in range(12)]
    for z in zones:
        hourly[z] = [v * factors[MONTH_OF_HOUR[h] - 1] for h, v in enumerate(hourly[z])]
    return factors


def zone_split(path, mapping, hourly, shaped):
    """Weight the zones of a book to the consumption its utility observed by zone.

    mappings/demand_zone_split.csv gives one year of consumption per zone. The series of
    each zone of the book is multiplied by one factor, the observed share over the share
    of the series, in place: every zone keeps its hourly shape and the book its total,
    and the energy shares, the zonal peaks and the coincident peak taken from the series
    afterwards carry the observed weights. Every zone of the book needs a row, a zone
    out of perimeter included, since it takes its share of the national energy too, and
    the rows of a book name one year. A country whose months demand_monthly_shapes.csv
    restates cannot take a split as well: the factors would move its months again.

    A book whose rows all state peak_mw, each zone's demand at the hour of the national
    peak of that year, then has each series brought to that observed ratio of peak-hour
    demand over mean demand (peak_stretch): the zone keeps its energy and the order of
    its hours, only the distance between its highs and lows moves.
    Returns {book: (year, source, {zone: factor}, {zone: stretch} or None)}.
    """
    by_z = {}
    for r in read_csv_dicts(path) if os.path.exists(path) else []:
        z = r["z"].strip()
        m = next((m for m in mapping if m["z"] == z), None)
        if z in by_z:
            raise ValueError("demand_zone_split.csv: {} given twice".format(z))
        if not (r.get("source") or "").strip():
            raise ValueError("demand_zone_split.csv: {} names no source".format(z))
        if m is None or not m["workbook"] or z not in hourly:
            raise KeyError("demand_zone_split.csv: {} has no profiled series in zones_demand.csv"
                           .format(z))
        if m["country"] in shaped:
            raise ValueError("demand_zone_split.csv: {} has its months restated in "
                             "demand_monthly_shapes.csv; one of the two".format(m["country"]))
        if float(r["gwh"]) <= 0:
            raise ValueError("demand_zone_split.csv: {} needs a consumption above zero".format(z))
        by_z[z] = r
    done = {}
    for code in sorted({m["workbook"] for m in mapping if m["z"] in by_z}):
        zones = [m["z"] for m in mapping if m["workbook"] == code]
        missing = [z for z in zones if z not in by_z]
        if missing:
            raise KeyError("demand_zone_split.csv: book {} has no row for {}"
                           .format(code, ", ".join(missing)))
        stated = {by_z[z]["year"].strip() for z in zones}
        if len(stated) != 1:
            raise ValueError("demand_zone_split.csv: book {} mixes the years {}"
                             .format(code, ", ".join(sorted(stated))))
        observed = sum(float(by_z[z]["gwh"]) for z in zones)
        total = sum(sum(hourly[z]) for z in zones)
        factors = {}
        for z in zones:
            factors[z] = (float(by_z[z]["gwh"]) / observed) / (sum(hourly[z]) / total)
            hourly[z] = [v * factors[z] for v in hourly[z]]
        peaks = [(by_z[z].get("peak_mw") or "").strip() for z in zones]
        stretch = None
        if any(peaks):
            if not all(peaks):
                raise ValueError("demand_zone_split.csv: book {} states peak_mw for some "
                                 "zones only".format(code))
            stretch = peak_stretch(hourly, zones, {
                z: float(by_z[z]["peak_mw"]) / (float(by_z[z]["gwh"]) * 1e3 / 8760.0)
                for z in zones})
        sources = sorted({by_z[z]["source"].strip() for z in zones})
        done[code] = (stated.pop(), "; ".join(sources), factors, stretch)
    return done


def peak_stretch(hourly, zones, ratio, rounds=10):
    """Bring each zone of a book to an observed ratio of its demand at the national
    peak hour over its mean demand, in place.

    Each series becomes a x series + (1 - a) x mean: the mean, hence the energy, and the
    order of the hours stay, and a is set so that the national peak hour lands on the
    ratio. It is the same affine stretch generate_demand.gms applies when a stated peak
    and energy disagree, done here so that the peak written out is the observed one.
    The national peak hour is taken again on the stretched series until it stays put.
    Returns {zone: a}.
    """
    base = {z: list(hourly[z]) for z in zones}
    n = len(base[zones[0]])
    mean = {z: sum(base[z]) / n for z in zones}
    hour = max(range(n), key=lambda h: sum(base[z][h] for z in zones))
    for _ in range(rounds):
        a = {}
        for z in zones:
            gap = base[z][hour] - mean[z]
            if gap <= 0 or ratio[z] <= 1:
                raise ValueError("demand_zone_split.csv: {} needs its peak-hour demand above "
                                 "its mean, in the series and in the source".format(z))
            a[z] = (ratio[z] - 1.0) * mean[z] / gap
            hourly[z] = [a[z] * v + (1.0 - a[z]) * mean[z] for v in base[z]]
            if min(hourly[z]) <= 0:
                raise ValueError("demand_zone_split.csv: the stretch of {} (a {:.3f}) takes "
                                 "an hour below zero".format(z, a[z]))
        moved = max(range(n), key=lambda h: sum(hourly[z][h] for z in zones))
        if moved == hour:
            return a
        hour = moved
    raise ValueError("demand_zone_split.csv: the national peak hour does not settle")


def calibrate(rows, mapping, legacy_energy, hourly, years, path):
    """Bring the zones of a country to an observed or published level.

    mappings/demand_calibration.csv, one mode per country. 'scale' holds one year of
    observed energy: the whole 2020 series of the country, energy and peak alike, is
    multiplied by the ratio of that energy to the 2020 energy of the same year, so the
    shape and the growth of the 2020 series stay and only the level moves; it applies
    to the legacy zones only. 'series' holds a published trajectory of energy, and of
    peak where the source states one; the years between two stated ones are
    interpolated at their compound rate, those past the last extended at its own.

    A legacy country (Afghanistan, Pakistan) splits each year over its zones by their
    2020 shares, energy and peak alike, and needs the peak. A country with an hourly
    profile splits the energy by the profile shares, every zone of the country counted,
    the ones out of perimeter included, so the zones that stay keep their true weight.
    Its zonal peaks come from the profile: the stated country peak times the zone's own
    peak over the coincident one, or, where no peak is stated, the zonal energy over
    the zone's load factor, so energy, peak and shape stay consistent and
    generate_demand.gms has nothing to stretch. Returns one report row per country and
    model year.
    """
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        lines = list(csv.DictReader(fh))
    by_country = collections.OrderedDict()
    for ln in lines:
        by_country.setdefault(ln["country"].strip(), []).append(ln)
    report = []
    for country, spec in by_country.items():
        legacy = [m["z"] for m in mapping
                  if m["country"] == country and not m["workbook"] and in_model(m)]
        profiled = [m["z"] for m in mapping if m["country"] == country and m["workbook"]]
        if legacy and profiled:
            raise ValueError("demand_calibration.csv: {} mixes legacy and profiled zones"
                             .format(country))
        zones = legacy or profiled
        if not zones:
            raise KeyError("demand_calibration.csv: {} has no zone in zones_demand.csv"
                           .format(country))
        modes = {ln["mode"].strip() for ln in spec}
        if len(modes) != 1:
            raise ValueError("demand_calibration.csv: {} mixes modes {}".format(country, modes))
        mode = modes.pop()
        before_e = {y: sum(rows[(z, "Energy")][y] for z in zones) for y in years}
        before_p = {y: sum(rows[(z, "Peak")][y] for z in zones) for y in years}
        if mode == "scale" and profiled:
            raise ValueError("demand_calibration.csv: 'scale' is for legacy zones, {} has "
                             "a profile; state a series".format(country))
        if mode == "scale":
            ln = spec[0]
            year, level = int(ln["year"]), float(ln["energy_gwh"])
            legacy = sum(v for (z, y), v in legacy_energy.items() if z in zones and y == year)
            if legacy <= 0:
                raise ValueError("demand_calibration.csv: the 2020 series has no {} for {}"
                                 .format(year, country))
            factor = level / legacy
            for z in zones:
                for kind in ("Energy", "Peak"):
                    rows[(z, kind)] = {y: v * factor for y, v in rows[(z, kind)].items()}
            how = ("x{:.3f}, {:.0f} GWh observed in {} against {:.0f} in the 2020 series"
                   .format(factor, level, year, legacy))
        elif mode == "series":
            stated = sorted(int(ln["year"]) for ln in spec)
            e = extend({int(ln["year"]): float(ln["energy_gwh"]) for ln in spec}, years)
            peaks = {int(ln["year"]): float(ln["peak_mw"]) for ln in spec
                     if (ln.get("peak_mw") or "").strip()}
            if peaks and len(peaks) != len(spec):
                raise ValueError("demand_calibration.csv: {} states a peak for some years "
                                 "only".format(country))
            if legacy and not peaks:
                raise ValueError("demand_calibration.csv: legacy {} needs its peak"
                                 .format(country))
            p = extend(peaks, years) if peaks else None
            if legacy:
                for z in zones:
                    rows[(z, "Energy")] = {y: e[y] * rows[(z, "Energy")][y] / before_e[y]
                                           for y in years}
                    rows[(z, "Peak")] = {y: p[y] * rows[(z, "Peak")][y] / before_p[y]
                                         for y in years}
                split = "zones split by their 2020 shares"
            else:
                n = len(hourly[zones[0]])
                coincident = max(sum(hourly[z][h] for z in zones) for h in range(n))
                for z in zones:
                    share = sum(hourly[z]) / sum(sum(hourly[zz]) for zz in zones)
                    rows[(z, "Energy")] = {y: e[y] * share for y in years}
                    if p:
                        rows[(z, "Peak")] = {y: p[y] * max(hourly[z]) / coincident
                                             for y in years}
                    else:
                        rows[(z, "Peak")] = {y: e[y] * share * 1e3 * max(hourly[z])
                                             / sum(hourly[z]) for y in years}
                split = ("zones split by the profile; peak {}".format(
                    "stated, zones by their own peak over the coincident one" if p else
                    "from the load factor of each zone's profile"))
            how = ("series stated in {}, interpolated between, extended after at its own "
                   "rate; {}".format(", ".join(str(y) for y in stated), split))
        else:
            raise ValueError("demand_calibration.csv: unknown mode " + mode)
        kept = [z for z in zones if in_model(next(m for m in mapping if m["z"] == z))]
        for y in years:
            report.append([country, mode, y, round(before_e[y], 1),
                           round(sum(rows[(z, "Energy")][y] for z in zones), 1),
                           round(before_p[y], 1),
                           round(sum(rows[(z, "Peak")][y] for z in zones), 1),
                           round(sum(rows[(z, "Energy")][y] for z in kept), 1),
                           how if y == years[0] else ""])
    return report


# ── Assembly ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deca", default=DEFAULT_DECA)
    ap.add_argument("--scenario", default="Reference",
                    help="DeCA scenario taken as the reference (Reference | Net Zero)")
    ap.add_argument("--target", default=os.path.join(REPO, "epm", "input", "data_casa"))
    ap.add_argument("--reference", default=os.path.join(REPO, "epm", "input", "data_casa_2020"))
    ap.add_argument("--shared", default=None,
                    help="CASA team shared folder, root of the files named in "
                         "mappings/demand_hourly_sources.csv")
    args = ap.parse_args()

    out_dir = os.path.join(HERE, "extracted")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    # model years, read from y.csv: nothing is hard-coded
    with io.open(os.path.join(args.target, "y.csv"), encoding="utf-8-sig", newline="") as fh:
        years = [int(r[0]) for r in list(csv.reader(fh))[1:] if r and r[0].strip()]

    # lookup table EPM zone -> DeCA columns
    with io.open(os.path.join(HERE, "mappings", "zones_demand.csv"),
                 encoding="utf-8-sig", newline="") as fh:
        mapping = list(csv.DictReader(fh))

    books = sorted({m["workbook"] for m in mapping if m["workbook"]})
    evolution, profiles = {}, {}
    for code in books:
        wb = workbook(args.deca, code)
        evolution[code] = read_evolution(wb["Demand Evolution"])
        cols = sorted({c for m in mapping if m["workbook"] == code
                       for c in m["profile_columns"].split(";") if c})
        profiles[code] = read_profile(wb["Demand Profile"], cols)
        wb.close()

    # ---- audit log: both scenarios, by country
    with io.open(os.path.join(out_dir, "deca_demand_annual.csv"), "w",
                 encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["workbook", "scenario", "type", "year", "value"])
        for code, ev in sorted(evolution.items()):
            for (scen, unit), series in sorted(ev.items()):
                for y in sorted(series):
                    w.writerow([code, scen, unit, y, round(series[y], 3)])

    # ---- hourly series aggregated to EPM zones (intermediate deliverable)
    hourly = {}
    for m in mapping:
        if not m["workbook"]:
            continue
        cols = [c for c in m["profile_columns"].split(";") if c]
        series = profiles[m["workbook"]]
        hourly[m["z"]] = [sum(series[c][h] for c in cols) for h in range(len(series[cols[0]]))]

    # metered series replace the DeCA profile where the country sent one
    observed, observed_rows = observed_hourly(
        os.path.join(HERE, "mappings", "demand_hourly_sources.csv"), args.shared)
    for z, values in observed.items():
        if z not in hourly:
            raise KeyError("demand_hourly_sources.csv: {} has no DeCA profile to replace"
                           .format(z))
        hourly[z] = values

    # metering faults out, on every series of 8760 hours
    cleaned = {z: despike(v) for z, v in hourly.items() if len(v) == 8760}

    # stated monthly shapes, one per country
    shapes = read_csv_dicts(os.path.join(HERE, "mappings", "demand_monthly_shapes.csv"))
    reshaped = {}
    for r in shapes:
        country = r["country"].strip()
        zones_c = [m["z"] for m in mapping if m["country"] == country and m["workbook"]]
        if not zones_c or any(len(hourly[z]) != 8760 for z in zones_c):
            raise ValueError("demand_monthly_shapes.csv: {} has no 8760 h series"
                             .format(country))
        monthly = [float(v) for v in r["monthly_gwh"].split(";")]
        if len(monthly) != 12:
            raise ValueError("demand_monthly_shapes.csv: {} needs 12 months".format(country))
        reshaped[country] = monthly_reshape(hourly, zones_c, monthly)

    with io.open(os.path.join(out_dir, "deca_demand_hourly.csv"), "w",
                 encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["z", "hour", "MW"])
        for z in sorted(hourly):
            for h, v in enumerate(hourly[z], 1):
                w.writerow([z, h, round(v, 3)])

    # observed zonal weights, after the file above, which keeps the series as measured
    split = zone_split(os.path.join(HERE, "mappings", "demand_zone_split.csv"), mapping, hourly,
                       {r["country"].strip() for r in shapes})

    # ---- pDemandForecast
    legacy_energy, legacy_peak = legacy_demand(args.reference)
    rows, diag, warnings = {}, [], []

    for code in books:
        zones = [m for m in mapping if m["workbook"] == code]
        ev = evolution[code]
        try:
            e_country = ev[(args.scenario, "Energy")]
            p_country = ev[(args.scenario, "Peak")]
        except KeyError:
            raise KeyError("book {}: scenario '{}' missing (available: {})"
                           .format(code, args.scenario, sorted({s for s, _ in ev})))

        # Unit guard. A peak cannot be lower than the average load: when it is, the
        # block is in GW under an MW label. That is the case of the TJ book, which
        # reports a 3.72 MW peak for 19.6 TWh.
        mean_mw = max(e_country.values()) * 1e3 / 8760.0
        if max(p_country.values()) < mean_mw:
            p_country = {y: v * 1e3 for y, v in p_country.items()}
            warnings.append("   {}: peaks multiplied by 1000, the block was in GW "
                            "under an MW label".format(code))

        tot = {z["z"]: sum(hourly[z["z"]]) for z in zones}
        grand = sum(tot.values())
        pk = {z["z"]: max(hourly[z["z"]]) for z in zones}
        n = len(hourly[zones[0]["z"]])
        coincident = max(sum(hourly[z["z"]][h] for z in zones) for h in range(n))

        # the country peak of the profile is the yardstick; the trajectory is DeCA's
        base = min(y for y in p_country if y in e_country)
        for z in zones:
            share = tot[z["z"]] / grand
            ratio = pk[z["z"]] / coincident        # own peak / coincident peak
            rows[(z["z"], "Energy")] = {y: e_country.get(y, 0.0) * share for y in years}
            rows[(z["z"], "Peak")] = {y: p_country.get(y, 0.0) * ratio for y in years}
        diag.append("   {}  share {} | coincidence {:.2f} | profile base {:.1f} TWh vs DeCA {} {:.1f} TWh{}"
                    .format(code, " / ".join("{} {:.1f}%".format(z["z"], 100 * tot[z["z"]] / grand)
                                             for z in zones),
                            sum(pk.values()) / coincident, grand / 1e6, base,
                            e_country[base] / 1e3,
                            " | weighted to the {} split, {}{}".format(
                                split[code][0], " ".join("{} x{:.4f}".format(z, f) for z, f
                                                         in sorted(split[code][2].items())),
                                "; stretched to the observed peak hour, {}".format(
                                    " ".join("{} a {:.3f}".format(z, a) for z, a
                                             in sorted(split[code][3].items())))
                                if split[code][3] else "")
                            if code in split else ""))

    for m in mapping:
        if m["workbook"] or not in_model(m):
            continue
        e = extend({y: v for (zz, y), v in legacy_energy.items() if zz == m["z"]}, years)
        p = extend({y: v for (zz, y), v in legacy_peak.items() if zz == m["z"]}, years)
        rows[(m["z"], "Energy")], rows[(m["z"], "Peak")] = e, p

    calibration = calibrate(rows, mapping, legacy_energy, hourly, years,
                            os.path.join(HERE, "mappings", "demand_calibration.csv"))

    order = [m["z"] for m in mapping if in_model(m)]
    dropped = [m["z"] for m in mapping if not in_model(m)]
    path = os.path.join(out_dir, "pDemandForecast.csv")
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["z", "type"] + [str(y) for y in years])
        for z in order:
            for kind in ("Energy", "Peak"):
                w.writerow([z, kind] + [round(rows[(z, kind)][y], 1) for y in years])

    with io.open(os.path.join(out_dir, "demand_calibration_report.csv"), "w",
                 encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["country", "mode", "year", "energy_before_gwh", "energy_gwh",
                    "peak_before_mw", "peak_mw", "energy_in_model_gwh", "how"])
        w.writerows(calibration)

    print("Scenario used: {}".format(args.scenario))
    for r in observed_rows:
        z = r["z"].strip()
        print("   {}: metered series, {:.2f} TWh, peak {:.0f} MW, {}".format(
            z, sum(hourly[z]) / 1e6, max(hourly[z]), r["file"].strip()))
    for z in sorted(cleaned):
        if cleaned[z]:
            print("   {}: {} metering fault hour(s) replaced by the same-hour median"
                  .format(z, len(cleaned[z])))
    for country, factors in reshaped.items():
        print("   {}: months brought to the stated shape, factors {}".format(
            country, " ".join("{:.2f}".format(f) for f in factors)))
    for r in calibration:
        if r[8]:
            print("   {} ({}): {}; {}: {:.1f} TWh and {:.0f} MW against {:.1f} TWh and "
                  "{:.0f} MW before".format(r[0], r[1], r[8], r[2], r[4] / 1e3,
                                            r[6], r[3] / 1e3, r[5]))
    print("\n".join(diag))
    print("\n".join(warnings))
    if dropped:
        print("Out of perimeter, share taken but not written: {}".format(", ".join(dropped)))
    print("Written: {}".format(path))
    for y in (years[0], years[-1]):
        tot_e = sum(rows[(z, "Energy")][y] for z in order)
        tot_p = sum(rows[(z, "Peak")][y] for z in order)
        print("   {}: {:.1f} TWh, sum of zonal peaks {:.0f} MW"
              .format(y, tot_e / 1e3, tot_p))


if __name__ == "__main__":
    main()
