# -*- coding: utf-8 -*-
"""Rebuild the seasonal availability of the fleet, hydro plant by hydro plant.

    python data_build/build_hydro.py

Reads:
    mappings/seasons_months.csv   the season set and the months behind it
    mappings/hydro_plants.csv     one line per hydro unit of the model, hand-edited
    mappings/availability.csv     the outage rate of a new thermal (tech, fuel) pair
    extracted/pGenDataInput.csv   the fleet, to see whom the table is missing
    extracted/thermal_derating.csv  the DeCA derating of an existing thermal unit
    extracted/pStorageDataInput.csv  the storage units, written at 1 in every season
    mappings/hydro_shapes.csv     observed monthly generation, the seasonal shape of a fleet
    mappings/hydro_calibration.csv  the hydro fleets brought to an observed generation,
                                    and the energy path of the plants not there yet
    <target>/zcmap.csv, <target>/y.csv  zones to countries, and the model years
    <reference>/supply/pAvailabilityCustom.csv   the 2020 values, used as the base
    the DeCA AssumptionBooks                     sheets HydroPP and Hydro Profile

RUN ORDER IS build_fleet.py, THEN build_costs.py, THEN build_hydro.py. The fleet is
read here to catch the units the availability table does not cover, and the derating
this script applies is the one build_costs.py extracts on its way through the DeCA
thermal sheets.

Writes:
    extracted/pAvailabilityCustom.csv        taken as is by the build
    extracted/pAvailabilityDefault.csv       idem
    extracted/pEvolutionAvailability.csv     idem, the yearly factor of the units on a path
    extracted/hydro_availability_report.csv  what each unit was given, and why

THE THERMAL SIDE IS A FOURTH METHOD, deca_outage, and it asks a different question of
an existing unit than of one still to be built.

A CANDIDATE is written at the pair rate of availability.csv, 0.90 across the seasons.
That is DeCA's own arithmetic for a plant in working order: it gives the same two
outage rates to every thermal unit of the five countries it covers, 5% forced and 5%
scheduled. A plant that does not exist yet has no history of dereliction, so the pair
rate is all there is to say about it, and it is what the two Kyrgyz coal candidates
get in place of the 1 the 2020 table gave them -- a fifth of the year of outage simply
missing -- and what NEPS_HERAT_ST_Coal_cand gets in place of 0.0329 in Q1 alone, which
is a typo and not an assumption.

AN EXISTING UNIT IS WRITTEN AT ITS OWN DERATING, because DeCA states an Available
capacity beside the Installed capacity of every plant it carries and the gap between
the two is the plant's condition, unit by unit. thermal_derating.csv holds the ratio
with the 0.90 of outage in it once: multiplied in where DeCA states an available
capacity of its own, 0.4655 for Bishkek, whose 812 MW book capacity is available at
420; left alone where the book computes the available capacity net of the outage
already, 0.90 for the second Dushanbe set (build_costs.read_thermal). Ignoring it would have
told the model that a Soviet CHP nobody has maintained since 1991 and a 2018 combined
cycle are the same machine. The 2020 model wrote 0.85 everywhere and named no source;
BISHKEK_CHP_2023 alone sat at 0.3085, which was the right instinct -- a real derating
hidden in the availability column -- and lands at 0.4655 once DeCA states it, so 310
MW effective out of the 666 the model carries rather than 205.

OUTSIDE THE FIVE COUNTRIES NOTHING MOVES. Pakistan and Afghanistan keep their 2020
availability, because the rule of this build is that DeCA wins where DeCA and 2020
disagree and on a Pakistani plant DeCA says nothing at all. Carrying the Central Asian
median south would be inventing a number for a fleet no source in hand describes, and
inventing it in the one place it would move the answer: Pakistan is the demand this
study asks whether Central Asian power is worth exporting to. The median is still
computed and written into thermal_derating.csv for the units inside the perimeter that
the mapping could not match to a book plant, where the country is described and only
the plant is not.

WHAT THE MAPPING DELIBERATELY DOES NOT NAME is hydro, solar, wind, imports and
storage. For those the column is not an outage rate but the resource itself -- the
seasonal water of a reservoir, a profile that already carries the weather -- and a
plant-level number must not be overwritten by a technology-level one.

Three methods, declared per unit in the mapping:

    deca_profile  the season is the mean of the DeCA monthly utilisation factors over
                  its months, weighted by the length of each month. Used where DeCA
                  carries a profile of its own for the plant and not the national
                  average.
    deca_level    the 2020 seasonal shape is kept and rescaled so that the annual mean
                  equals the DeCA capacity factor, yearly production over installed
                  capacity. Reservoir operation is a modelling choice that DeCA does
                  not describe; the energy of a year is a measurement, and that is what
                  is taken.
    keep_2020     untouched.

A rescaling that would push a season above 1 is clipped and reported: availability is
a share of the capacity, it cannot exceed it.

THE TABLE IS THEN COMPLETED AGAINST THE FLEET, and that is not a formality. The 2020
table covered its 403 units exactly; the 16 solar and wind candidates this build adds
from 2031 had no line at all, and a generator absent from pAvailability is not given a
default of one, it is given ZERO: base.gms:812 then writes vPwrOut = 0 for the whole
horizon, so the unit can be built and produces nothing. Solar happened to be rescued by
the generic fallback of the model, which carries a PV/Solar line; wind was not, its
technology being written WT here and OnshoreWind there, so EIGHT WIND CANDIDATES WERE
SILENTLY DEAD. A missing unit is completed with the value its own technology and fuel
already carry elsewhere in the table, and the step refuses to guess when that value is
not unanimous.
"""

import argparse
import collections
import csv
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
BOOK = "20250306_DeCA - AssumptionBook - {}_V5.1_Clean.xlsx"


def read_csv(path):
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        return next(rd), [r for r in rd if any(c.strip() for c in r)]


def write_csv(path, header, rows):
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def num(x):
    """A number, or None. Empty cells and text both come back as None."""
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):
        return None


def seasons(path):
    """[(season, months, hours)] read from the mapping, in file order."""
    header, rows = read_csv(path)
    i = {name.strip(): j for j, name in enumerate(header)}
    out = []
    for r in rows:
        months = [int(m) for m in r[i["months"]].split(",") if m.strip()]
        out.append((r[i["season"]].strip(), months,
                    24.0 * sum(MONTH_DAYS[m - 1] for m in months)))
    total = sum(h for _, _, h in out)
    if abs(total - 8760.0) > 24.0:
        raise ValueError("the seasons cover {:.0f} h, not a year".format(total))
    return out


def legacy_of(path):
    """season -> the season of the 2020 model it inherits its value from.

    The two sets overlap in name without overlapping in meaning: Q1, Q2 and Q4 stand
    for the same months in both, but the 2020 Q3 was one five-month summer where ours
    is two, Q3a and Q3b, and the 2020 Q5 was a 130 h peak block that has no successor
    here at all. The mapping says which feeds which so that neither set has to match
    the other.
    """
    header, rows = read_csv(path)
    i = {name.strip(): j for j, name in enumerate(header)}
    return dict((r[i["season"]].strip(), r[i["legacy"]].strip()) for r in rows)


def header_row(rows, label):
    """Index of the row that holds the column names, found by one of them."""
    for i, r in enumerate(rows):
        if any(isinstance(c, str) and c.strip() == label for c in r):
            return i
    raise KeyError("no header row carrying " + label)


def columns(row):
    """Column name -> index, first occurrence wins.

    The month names are repeated once per hydrology scenario, so the last occurrence
    would silently read a scenario nobody asked for.
    """
    out = {}
    for j, c in enumerate(row):
        if isinstance(c, str) and c.strip() and c.strip() not in out:
            out[c.strip()] = j
    return out


def scenario_column(rows, h, label):
    """Column where the wanted scenario block starts, above the header row."""
    for i in (h - 1, h - 2, h - 3):
        if i < 0:
            continue
        for j, c in enumerate(rows[i]):
            if isinstance(c, str) and c.strip() == label:
                return j
    return None


def read_book(path, scenario="Reference"):
    """Plant name -> capacity, yearly production, monthly profile."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    plants = {}

    rows = list(wb["HydroPP"].iter_rows(values_only=True))
    h = header_row(rows, "Country")
    col = columns(rows[h])
    for r in rows[h + 1:]:
        name = r[col["Name"]] if "Name" in col else None
        if not isinstance(name, str) or not name.strip():
            continue
        cap = num(r[col["Capacity (MW)"]]) if "Capacity (MW)" in col else None
        gwh = num(r[col["Yearly production [GWh]"]]) if "Yearly production [GWh]" in col else None
        plants[name.strip()] = {"cap": cap, "gwh": gwh, "profile": None}

    rows = list(wb["Hydro Profile"].iter_rows(values_only=True))
    h = header_row(rows, "Country")
    col = columns(rows[h])
    jan = scenario_column(rows, h, scenario)
    if jan is None:
        jan = col[MONTH_NAMES[0]]
    if not all(isinstance(rows[h][jan + k], str)
               and rows[h][jan + k].strip() == MONTH_NAMES[k] for k in range(12)):
        raise ValueError("the twelve months do not follow the scenario column in "
                         + os.path.basename(path))
    for r in rows[h + 1:]:
        name = r[col["Name"]]
        if not isinstance(name, str) or not name.strip():
            continue
        vals = [num(r[jan + k]) for k in range(12)]
        if any(v is None for v in vals):
            continue
        plants.setdefault(name.strip(), {"cap": None, "gwh": None, "profile": None})
        plants[name.strip()]["profile"] = vals
    wb.close()
    return plants


def to_seasons(monthly, season_set):
    """Monthly values -> one value per season, weighted by the length of the months."""
    out = []
    for _, months, _ in season_set:
        days = sum(MONTH_DAYS[m - 1] for m in months)
        out.append(sum(monthly[m - 1] * MONTH_DAYS[m - 1] for m in months) / days)
    return out


def annual(values, season_set):
    """Hour-weighted mean of a seasonal series."""
    hours = [h for _, _, h in season_set]
    return sum(v * h for v, h in zip(values, hours)) / sum(hours)


def for_pair(table, tech, fuel):
    """The row that speaks for this pair, the exact one first, then the wildcard."""
    return table.get((tech, fuel)) or table.get((tech, "*"))


def fleet_pairs(fleet_path):
    """(tech, fuel, zone, status) of every unit of the fleet, by generator name."""
    header, gens = read_csv(fleet_path)
    col = {c.strip(): j for j, c in enumerate(header)}
    return dict((r[0].strip(), (r[col["tech"]].strip(), r[col["fuel"]].strip(),
                                r[col["z"]].strip(), r[col["Status"]].strip()))
                for r in gens)


def complete(out, names, fleet_path, report):
    """The lines the fleet needs and the availability table does not have.

    A unit missing here is a unit at zero, not a unit at one, so the gap has to be
    closed rather than reported. The value is the one its own (tech, fuel) already
    carries in the table, by majority: the 24 solar units of the model are 22 at one
    in every season and 2 derated for a partial first year, and it is the 22 that
    describe the technology. A tie is refused rather than settled by file order, and
    so is a pair no unit of which is in the table, which is how a hydro candidate
    would be caught: reservoir operation is plant data, nothing about it could
    honestly be copied from a neighbour.
    """
    header, gens = read_csv(fleet_path)
    col = {c.strip(): j for j, c in enumerate(header)}
    have = set(r[0] for r in out)
    known = {}
    for r in out:
        g = r[0]
        for x in gens:
            if x[0].strip() == g:
                known.setdefault((x[col["tech"]].strip(), x[col["fuel"]].strip()),
                                 collections.Counter())[tuple(r[1:])] += 1
                break

    added = []
    for x in gens:
        g = x[0].strip()
        if g in have:
            continue
        key = (x[col["tech"]].strip(), x[col["fuel"]].strip())
        seen = known.get(key)
        if not seen:
            raise KeyError("no availability anywhere for " + " ".join(key)
                           + ", needed by " + g)
        top = seen.most_common(2)
        if len(top) > 1 and top[0][1] == top[1][1]:
            raise ValueError("the units of " + " ".join(key) + " are split evenly "
                             "between two availabilities, so " + g + " cannot be "
                             "completed")
        values = list(top[0][0])
        added.append([g] + values)
        report.append([g, x[col["z"]].strip(), "", "", "completed", "fleet_default",
                       "", "", ",".join(values),
                       "absent from the 2020 table, given what {0} of the {1} "
                       "{2} units carry".format(top[0][1], sum(seen.values()),
                                                " ".join(key))])
    return added


def storage_rows(out, names, storage_path, report):
    """One line at 1 in every season for each storage unit of pStorageDataInput.

    input_treatment.py fills pAvailability from the custom table for the storage units
    too, and a battery it does not find is a battery at zero, which is what the
    November runs carried: sixteen candidates the model could buy and never charge.
    The 1 is the data_test convention for a battery, Storage Battery 1 in every
    season: a battery has no resource to be available, its losses are in the
    round-trip efficiency.
    """
    if not os.path.isfile(storage_path):
        return []
    header, rows = read_csv(storage_path)
    col = {c.strip(): j for j, c in enumerate(header)}
    have = set(r[0] for r in out)
    added = []
    for r in rows:
        g = r[0].strip()
        if g in have:
            continue
        added.append([g] + ["1"] * len(names))
        report.append([g, r[col["z"]].strip(), "", "", "storage", "unit_at_1", "", "",
                       "1.0000", "a storage unit is available in every season; absent "
                       "from the table, so at zero, in the November 2026 runs"])
    return added


def scaled(values, f):
    """Seasonal values times f, a season capped at 1."""
    return [min(v * f, 1.0) for v in values]


def settle(parts, target, f, season_set):
    """The factor that brings sum(weight x annual(values x factor, capped at 1)) to target.

    parts is [(weight, seasonal values)] and f the closed-form factor, the target over
    the uncapped sum. It stands when no season it scales goes above 1, so a row that
    does not reach 1 keeps the arithmetic it always had. Otherwise the capped sum,
    which rises with the factor, is bisected between f and the factor that puts every
    season at 1, and a target above what every season at 1 delivers is refused.
    """
    parts = [(w, v) for w, v in parts if w > 0]
    if all(max(v) * f <= 1.0 for _, v in parts):
        return f

    def total(x):
        return sum(w * annual(scaled(v, x), season_set) for w, v in parts)

    top = 1.0 / min(x for _, v in parts for x in v if x > 0)
    if total(top) < target * (1.0 - 1e-9):
        raise ValueError("{0:.6g} is more than these units deliver with every season "
                         "at 1, {1:.6g}".format(target, total(top)))
    lo, hi = f, top
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def knots(text):
    """'year:GWh;year:GWh' -> [(year, GWh)], the years rising."""
    out = []
    for item in text.split(";"):
        if item.strip():
            year, value = item.split(":")
            out.append((int(year), float(value)))
    if any(b[0] <= a[0] for a, b in zip(out, out[1:])):
        raise ValueError("hydro_calibration.csv: the years of a series must rise, " + text)
    return out


def along(points, year):
    """The series at a year, linear between its knots, None outside them."""
    if not points or year < points[0][0] or year > points[-1][0]:
        return None
    for (y0, v0), (y1, v1) in zip(points, points[1:]):
        if y0 <= year <= y1:
            return v0 + (v1 - v0) * (year - y0) / float(y1 - y0)
    return points[0][1]


def calibrate(out, names, season_set, fleet_path, zcmap_path, years, cal_path, raw,
              report):
    """Scale hydro availability to an observed generation, mappings/hydro_calibration.csv.

    A row's scope is a country, and then every existing hydro unit of it but the ones
    it excludes, or a list of generator patterns separated by semicolons (fnmatch,
    case-sensitive), which may name a unit of any status; exclude takes patterns too.
    With an observed capacity the target is a capacity factor, observed_gwh over
    observed_mw: a country gets one factor, the target over the capacity-weighted
    factor of its units in service in the first model year, and a list is brought to
    the target unit by unit. Without one the target is an energy, and the factor is
    the observed generation over what the units in service in the first model year
    deliver at their present availability; an excluded unit in service then keeps its
    own level, its path factor of that year included, and its energy is taken off the
    observed figure first. Rows apply in file order, so a unit held out of a country
    row is set by a row above it. The seasonal shape is kept either way: what moves is
    the level, which is all an annual figure can say. The factor scales the shape as
    hydro_shapes.csv gave it, before any season was clipped, and it is solved with the
    seasons capped at 1, so a unit that reaches 1 in a season still meets its target.

    A row may also carry a series, year:GWh pairs separated by semicolons: the energy
    of the scope in the years before it reaches the level above, its sets being
    rehabilitated one at a time or its reservoir still filling. For a model year inside
    the series, the units of the scope in service that year get one factor that brings
    their energy to the series, interpolated linearly between its knots; it is written
    to pEvolutionAvailability, and input_treatment.py multiplies their availability by
    one plus it. Outside the series the factor is 0 and the level holds.

    Returns the number of units moved, and generator -> {model year: factor}.
    """
    import fnmatch
    first_year = min(years)
    header, gens = read_csv(fleet_path)
    col = {c.strip(): j for j, c in enumerate(header)}
    _, zrows = read_csv(zcmap_path)
    country_of = dict((r[0].strip(), r[1].strip()) for r in zrows)
    hydro = {}
    for r in gens:
        if r[col["tech"]].strip() != "HY":
            continue
        z = r[col["z"]].strip()
        hydro[r[0].strip()] = (country_of.get(z, z), z, num(r[col["Capacity"]]) or 0.0,
                               int(num(r[col["StYr"]]) or 0),
                               int(num(r[col["RetrYr"]]) or 9999),
                               r[col["Status"]].strip())
    units = dict((g, u) for g, u in hydro.items() if u[5] == "1")
    countries = set(u[0] for u in units.values())
    rows = dict((r[0], r) for r in out)
    hours = float(sum(h for _, _, h in season_set))
    moved, evol = 0, {}

    def now(g):
        return [float(v) for v in rows[g][1:]]

    def live(g, year=first_year):
        # RetrYr is the last year a unit runs: main.gms:882 fixes its capacity while
        # RetrYr >= y, over the zero main.gms:864 writes, with economic retirement off.
        return hydro[g][3] <= year <= hydro[g][4]

    def hit(g, patterns):
        return any(fnmatch.fnmatchcase(g, p) for p in patterns)

    def delivered(g, year=first_year):
        # GWh in a year at the unit's availability, its path factor of the year included
        f = 1.0 + evol.get(g, {}).get(year, 0.0)
        return annual(scaled(now(g), f), season_set) * hydro[g][2] * hours / 1e3

    header, lines = read_csv(cal_path)
    ci = {c.strip(): j for j, c in enumerate(header)}
    for ln in lines:
        scope = ln[ci["scope"]].strip()
        gwh = float(ln[ci["observed_gwh"]])
        mw = num(ln[ci["observed_mw"]])
        exclude = [x.strip() for x in ln[ci["exclude"]].split(";") if x.strip()]
        path = knots(ln[ci["series"]]) if "series" in ci else []
        named = scope not in countries
        if named:
            patterns = [p.strip() for p in scope.split(";") if p.strip()]
            unknown = [p for p in patterns if not any(hit(g, [p]) for g in hydro)]
            chosen = sorted(g for g in hydro if hit(g, patterns))
        else:
            unknown = []
            chosen = sorted(g for g, u in units.items() if u[0] == scope)
        chosen = [g for g in chosen if not hit(g, exclude)]
        unknown += [g for g in chosen if g not in rows]
        if unknown or not chosen:
            raise KeyError("hydro_calibration.csv: no hydro unit with an availability "
                           "for " + scope + (": " + ", ".join(unknown) if unknown else ""))
        again = [g for g in chosen if g in evol]
        if again:
            raise ValueError("hydro_calibration.csv: " + scope + " moves " + ", ".join(again)
                             + ", which a row above has put on a path")
        base = dict((g, raw.get(g) or now(g)) for g in chosen)

        def level(g):
            return annual(base[g], season_set)

        on = [g for g in chosen if live(g)]
        cap_on = sum(hydro[g][2] for g in on)
        if mw:
            target = gwh * 1e3 / (mw * hours)
            if named:
                factors = dict((g, settle([(1.0, base[g])], target, target / level(g),
                                          season_set) if level(g) > 0 else 1.0)
                               for g in chosen)
                basis = "capacity factor {0:.3f}, unit by unit".format(target)
            else:
                have = (sum(level(g) * hydro[g][2] for g in on) / cap_on) if cap_on else 0.0
                if have <= 0:
                    raise ValueError("no unit of " + scope + " in service in "
                                     + str(first_year))
                f = settle([(hydro[g][2], base[g]) for g in on], target * cap_on,
                           target / have, season_set)
                factors = dict((g, f) for g in chosen)
                basis = ("capacity factor {0:.3f} against {1:.3f} over {2:.0f} MW in "
                         "service in {3}".format(target, have, cap_on, first_year))
        else:
            # An excluded unit in service in the first model year is part of what the
            # source observed: it keeps the level an earlier row gave it, and its
            # energy comes off the observed figure before the others are scaled.
            held = sorted(g for g in units if hit(g, exclude) and g in rows and live(g)
                          and (named or units[g][0] == scope))
            held_gwh = sum(delivered(g) for g in held)
            have = sum(level(g) * hydro[g][2] * hours / 1e3 for g in on)
            if have <= 0 or gwh <= held_gwh:
                raise ValueError("no unit of " + scope + " in service in " + str(first_year)
                                 + " to carry the observed energy")
            f = settle([(hydro[g][2] * hours / 1e3, base[g]) for g in on], gwh - held_gwh,
                       (gwh - held_gwh) / have, season_set)
            factors = dict((g, f) for g in chosen)
            basis = ("{0:.0f} GWh against {1:.0f} from {2:.0f} MW in service in {3}"
                     .format(gwh, have, cap_on, first_year))
            if held:
                basis += ", less {0:.0f} GWh held by {1}".format(held_gwh, ", ".join(held))

        done = []
        for g in chosen:
            f = factors[g]
            was = now(g)
            new = [v * f for v in base[g]]
            clipped = [min(v, 1.0) for v in new]
            rows[g][1:] = ["{0:.6g}".format(v) for v in clipped]
            raw[g] = [float("{0:.6g}".format(v)) for v in new]
            why = "x{0:.3f}, {1}".format(f, basis)
            if clipped != new:
                why += "; a season reached 1, the factor solved with it capped"
            done.append((g, was, clipped, why))

        tail = ""
        if path:
            steps, said = [], []
            for year in years:
                energy = along(path, year)
                if energy is None:
                    steps.append(0.0)
                    continue
                running = [g for g in chosen if live(g, year)]
                parts = [(hydro[g][2] * hours / 1e3, now(g)) for g in running]
                plain = sum(w * annual(v, season_set) for w, v in parts)
                if plain <= 0:
                    raise ValueError("hydro_calibration.csv: no unit of " + scope
                                     + " in service in " + str(year) + " for its series")
                step = settle(parts, energy, energy / plain, season_set) - 1.0
                step = 0.0 if abs(step) < 1e-9 else step
                steps.append(step)
                said.append("{0} {1:.0f} GWh from {2:.0f} MW, {3:+.1%}".format(
                    year, energy, sum(hydro[g][2] for g in running), step))
            for g in chosen:
                if any(live(g, year) for year in years):
                    evol[g] = dict(zip(years, steps))
            tail = ("; on its path in pEvolutionAvailability, " + ", ".join(said)
                    + ", the level from " + str(path[-1][0]))

        for g, was, clipped, why in done:
            report.append([g, hydro[g][1], "", "", "calibrated", "observed_level",
                           "{0:.4f}".format(annual(was, season_set)), "",
                           "{0:.4f}".format(annual(clipped, season_set)),
                           why + (tail if g in evol else "")])
            moved += 1
    return moved, evol


def shape(out, names, season_set, fleet_path, zcmap_path, shapes_path, raw, report):
    """Give hydro units an observed seasonal shape, mappings/hydro_shapes.csv.

    A row carries twelve monthly generations, January to December, in GWh, and a
    scope: a country, and then every hydro unit of it whatever its status, or a list
    of generator patterns separated by semicolons (fnmatch, case-sensitive). A unit
    named by a pattern takes that row and not its country's. The months become one
    index per season, the mean power of the season over the mean power of the year,
    and the unit keeps its annual level: season s gets level x index_s, the index
    normalised so that its hour-weighted mean is exactly one. The level is what
    hydro_calibration.csv then moves, and the shape survives it. A season pushed above
    1 is clipped and reported; the shape before the clip goes into raw, which is what
    the calibration scales, so that a level brought down puts the season back under 1
    where it belongs. Returns the number of units reshaped.
    """
    import fnmatch
    if not os.path.isfile(shapes_path):
        return 0
    header, gens = read_csv(fleet_path)
    col = {c.strip(): j for j, c in enumerate(header)}
    _, zrows = read_csv(zcmap_path)
    country_of = dict((r[0].strip(), r[1].strip()) for r in zrows)
    hydro = dict((r[0].strip(), (country_of.get(r[col["z"]].strip(), r[col["z"]].strip()),
                                 r[col["z"]].strip()))
                 for r in gens if r[col["tech"]].strip() == "HY")
    rows = dict((r[0], r) for r in out)

    header, lines = read_csv(shapes_path)
    ci = {c.strip(): j for j, c in enumerate(header)}
    chosen = {}
    for ln in lines:
        scope = ln[ci["scope"]].strip()
        monthly = [float(x) for x in ln[ci["monthly_gwh"]].split(";")]
        if len(monthly) != 12 or min(monthly) < 0 or sum(monthly) <= 0:
            raise ValueError("hydro_shapes.csv: twelve non-negative months expected "
                             "for " + scope)
        index = [v / annual(to_seasons(monthly, season_set), season_set)
                 for v in to_seasons(monthly, season_set)]
        named = scope not in set(c for c, _ in hydro.values())
        if named:
            pats = [p.strip() for p in scope.split(";") if p.strip()]
            hits = sorted(g for g in hydro if g in rows
                          and any(fnmatch.fnmatchcase(g, p) for p in pats))
        else:
            hits = sorted(g for g, (c, _) in hydro.items() if c == scope and g in rows)
        if not hits:
            raise KeyError("hydro_shapes.csv: no hydro unit with an availability for "
                           + scope)
        for g in hits:
            if named or g not in chosen or not chosen[g][2]:
                if named and g in chosen and chosen[g][2]:
                    raise ValueError("hydro_shapes.csv: " + g + " is named by two rows")
                chosen[g] = (scope, index, named)

    for g in sorted(chosen):
        scope, index, _ = chosen[g]
        was = [float(v) for v in rows[g][1:]]
        level = annual(was, season_set)
        new = [level * i for i in index]
        clipped = [min(v, 1.0) for v in new]
        rows[g][1:] = ["{0:.6g}".format(v) for v in clipped]
        raw[g] = [float("{0:.6g}".format(v)) for v in new]
        why = "shape of {0}: {1}".format(
            scope, " / ".join("{0} {1:.2f}".format(q, i) for q, i in zip(names, index)))
        if clipped != new:
            why += "; a season was clipped at 1"
        report.append([g, hydro[g][1], "", "", "shaped", "observed_shape",
                       "{0:.4f}".format(level), "",
                       "{0:.4f}".format(annual(clipped, season_set)), why])
    return len(chosen)


def main():
    ap = argparse.ArgumentParser(description="Rebuild the seasonal availability.")
    ap.add_argument("--reference", default=os.path.join("epm", "input", "data_casa_2020"))
    ap.add_argument("--target", default=os.path.join("epm", "input", "data_casa"))
    ap.add_argument("--books", default=os.path.join("..", "data_collection", "Mercados"))
    ap.add_argument("--scenario", default="Reference",
                    help="hydrology block of the Hydro Profile sheet")
    args = ap.parse_args()

    maps = os.path.join(HERE, "mappings")
    season_set = seasons(os.path.join(maps, "seasons_months.csv"))
    names = [q for q, _, _ in season_set]
    inherits = legacy_of(os.path.join(maps, "seasons_months.csv"))

    ref_path = os.path.join(REPO, args.reference, "supply", "pAvailabilityCustom.csv")
    ref_header, ref_rows = read_csv(ref_path)
    ref_col = {c.strip(): j for j, c in enumerate(ref_header)}
    missing = [inherits[q] for q in names if inherits[q] not in ref_col]
    if missing:
        raise KeyError("the reference has no column for " + ", ".join(missing))
    base, order = {}, []
    for r in ref_rows:
        g = r[ref_col["g"]].strip()
        order.append(g)
        base[g] = [num(r[ref_col[inherits[q]]]) or 0.0 for q in names]

    fleet_path = os.path.join(HERE, "extracted", "pGenDataInput.csv")
    fleet = fleet_pairs(fleet_path)
    aheader, arows = read_csv(os.path.join(maps, "availability.csv"))
    acol = {c.strip(): j for j, c in enumerate(aheader)}
    outage = dict(((r[acol["tech"]].strip(), r[acol["fuel"]].strip()),
                   r[acol["availability"]].strip()) for r in arows)
    dheader, drows = read_csv(os.path.join(HERE, "extracted",
                                           "thermal_derating.csv"))
    dcol = {c.strip(): j for j, c in enumerate(dheader)}
    derating = dict((r[0].strip(), (r[dcol["availability"]].strip(),
                                    r[dcol["source"]].strip())) for r in drows)

    header, rows = read_csv(os.path.join(maps, "hydro_plants.csv"))
    col = {c.strip(): j for j, c in enumerate(header)}
    plan = {}
    for r in rows:
        plan[r[col["g"]].strip()] = dict((k, r[col[k]].strip())
                                         for k in ("z", "book", "deca_plant", "method"))

    books = {}
    for cc in sorted(set(p["book"] for p in plan.values() if p["book"])):
        path = os.path.join(REPO, args.books, BOOK.format(cc))
        if not os.path.isfile(path):
            raise IOError("AssumptionBook missing: " + path)
        books[cc] = read_book(path, args.scenario)

    out, report = [], []
    for g in order:
        values = list(base.get(g, [0.0] * len(names)))
        p = plan.get(g)
        method = p["method"] if p else "not_hydro"
        deca = None
        if p and p["book"]:
            deca = books.get(p["book"], {}).get(p["deca_plant"])
        cf_ref = annual(values, season_set)
        cf_deca, applied, why = "", method, ""

        if method == "deca_profile":
            if deca and deca["profile"]:
                values = to_seasons(deca["profile"], season_set)
            else:
                applied, why = "keep_2020", "no monthly profile in DeCA for this plant"
        elif method == "deca_level":
            if deca and deca["cap"] and deca["gwh"]:
                cf = deca["gwh"] * 1000.0 / (deca["cap"] * 8760.0)
                cf_deca = round(cf, 4)
                if cf > 1.0:
                    applied, why = "keep_2020", "the DeCA capacity factor exceeds 1"
                elif cf_ref <= 0:
                    applied, why = "keep_2020", "the 2020 availability is zero"
                else:
                    values = [v * cf / cf_ref for v in values]
            else:
                applied, why = "keep_2020", "DeCA gives no capacity or no yearly production"

        rate, said = None, ""
        if p is None:
            tech, fuel, zone, status = fleet.get(g, ("", "", "", ""))
            pair = for_pair(outage, tech, fuel)
            if pair is None:
                # Hydro, solar, wind, imports, storage: the column is not an outage
                # rate there but the resource itself, and must not be overwritten.
                pass
            elif status != "1":
                rate = pair
                said = "the {0} rate of a new {1} on {2}".format(pair, tech, fuel)
            elif g in derating:
                rate, source = derating[g]
                said = "the derating of {0}, {1} available".format(source, rate)
            # An existing unit outside the DeCA perimeter falls through and keeps its
            # 2020 value, which is the whole of the Pakistani and Afghan fleet.
        if rate is not None:
            was = list(values)
            values = [float(rate)] * len(names)
            applied = "deca_outage"
            if ["{0:.6g}".format(v) for v in was] != ["{0:.6g}".format(v)
                                                      for v in values]:
                why = "was {0}, now {1}".format(
                    ", ".join("{0:.6g}".format(v) for v in was), said)
                report.append([g, zone, "", "", "thermal", applied,
                               "{0:.4f}".format(cf_ref), rate,
                               "{0:.4f}".format(float(rate)), why])

        clipped = [min(v, 1.0) for v in values]
        if clipped != values:
            why = (why + "; " if why else "") + "a season was clipped at 1"
        values = clipped

        out.append([g] + ["{0:.6g}".format(v) for v in values])
        if p:
            report.append([g, p["z"], p["book"], p["deca_plant"], method, applied,
                           "{0:.4f}".format(cf_ref), cf_deca,
                           "{0:.4f}".format(annual(values, season_set)), why])

    out += complete(out, names, fleet_path, report)
    stored = storage_rows(out, names, os.path.join(HERE, "extracted",
                                                   "pStorageDataInput.csv"), report)
    out += stored

    # Last, the level of the hydro fleets a source observes: the shapes above are
    # kept, their level is brought to what the plants delivered.
    target = os.path.join(REPO, args.target)
    years = sorted(int(r[0]) for r in read_csv(os.path.join(target, "y.csv"))[1]
                   if r[0].strip())
    raw = {}
    shaped = shape(out, names, season_set, fleet_path,
                   os.path.join(target, "zcmap.csv"),
                   os.path.join(maps, "hydro_shapes.csv"), raw, report)
    calibrated, evol = calibrate(out, names, season_set, fleet_path,
                                 os.path.join(target, "zcmap.csv"), years,
                                 os.path.join(maps, "hydro_calibration.csv"), raw, report)

    # The default table is read only for a (zone, tech, fuel) the custom table does
    # not cover unit by unit, which today is none of them: input_treatment fills
    # pAvailability from the custom rows first and reaches for the default only for
    # what is left. It is written all the same, for the pairs whose availability is a
    # technology property and not plant data, so that a generator added later without
    # a line of its own lands on a stated number instead of on zero. It also carried
    # the two-season header of data_test, which no longer matches this model.
    zones = sorted(set((z, tech, fuel) for tech, fuel, z, _s in fleet.values()
                       if for_pair(outage, tech, fuel) is not None))
    write_csv(os.path.join(HERE, "extracted", "pAvailabilityDefault.csv"),
              ["z", "tech", "fuel"] + names,
              [[z, tech, fuel] + [for_pair(outage, tech, fuel)] * len(names)
               for z, tech, fuel in zones])

    write_csv(os.path.join(HERE, "extracted", "pAvailabilityCustom.csv"),
              ["g"] + names, out)
    write_csv(os.path.join(HERE, "extracted", "hydro_availability_report.csv"),
              ["g", "z", "book", "deca_plant", "method", "applied",
               "annual_2020", "annual_deca", "annual_new", "note"], report)
    # Every model year is written, a 0 included. input_treatment.py interpolates the
    # factor between the years it is given and holds the last one to the horizon, so a
    # blank year would carry the factor of the year before it; the reader keeps a 0 as
    # a record (EPS), and 1 + 0 leaves the availability where it is.
    write_csv(os.path.join(HERE, "extracted", "pEvolutionAvailability.csv"),
              ["g"] + [str(y) for y in years],
              [[g] + ["{0:.6g}".format(evol[g][y]) for y in years] for g in sorted(evol)])

    thermal = [r for r in report if r[5] == "deca_outage"]
    hydro = [r for r in report if r[5] not in ("fleet_default", "deca_outage")]
    done = sum(1 for r in hydro if r[5] != "keep_2020")
    print("units      {0}, of which completed against the fleet {1}".format(
        len(out), sum(1 for r in report if r[5] == "fleet_default")))
    print("hydro      {0}, of which rebuilt from DeCA {1}".format(len(hydro), done))
    own = sum(1 for r in thermal if "derating" in r[9])
    print("thermal    {0} unit(s) moved, {1} on their own DeCA derating and {2} on the "
          "{3} pair rate(s)".format(len(thermal), own, len(thermal) - own,
                                    len(outage)))
    print("           {0} default row(s), {1} existing unit(s) left on 2020".format(
        len(zones), sum(1 for g, (t, f, z, st) in fleet.items()
                        if st == "1" and for_pair(outage, t, f) is not None
                        and g not in derating)))
    print("storage    {0} unit(s) written at 1 in every season".format(len(stored)))
    print("shaped     {0} hydro unit(s) from hydro_shapes.csv".format(shaped))
    print("calibrated {0} hydro unit(s) from hydro_calibration.csv, see the report"
          .format(calibrated))
    print("path       {0} hydro unit(s) on an energy path, written to "
          "pEvolutionAvailability.csv".format(len(evol)))
    print("seasons    " + ", ".join("{0} ({1:.0f} h)".format(q, h)
                                    for q, _, h in season_set))


if __name__ == "__main__":
    main()
