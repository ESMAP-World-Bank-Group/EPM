# -*- coding: utf-8 -*-
"""Commit the plants under construction to the fleet.

Usage, from the repository root, after build_fleet.py, build_costs.py and
build_hydro.py have run:

    python data_build/build_committed.py
    python -I data_build/build_committed.py --gem <the GEM tracker, xlsx or a csv cut of it>

Reads:
  data_build/mappings/committed_plants.csv        one row per GEM unit under construction: skip, add, replace or candidate
  data_build/mappings/gem_zones.csv               GEM city or province -> model zone, one * default per country
  data_build/mappings/availability.csv            (tech, fuel) -> availability of a thermal unit added
  data_build/extracted/pGenDataInput.csv          the fleet as build_hydro.py left it
  data_build/extracted/pAvailabilityCustom.csv    one row per fleet unit
  data_build/extracted/pCapexTrajectoriesDefault.csv
  data_build/extracted/pFuelPrice.csv             every fuel committed must have a price in its country
  <target>/pTechFuel.csv, <target>/y.csv, <target>/zcmap.csv   the model's pairs, years and zones
  --gem, optional: the Global Energy Monitor Global Integrated Power Tracker, xlsx or csv

Writes:
  data_build/extracted/pGenDataInput.csv              rewritten with the committed units
  data_build/extracted/pAvailabilityCustom.csv        one row appended per unit added
  data_build/extracted/pCapexTrajectoriesDefault.csv  a flat row appended per (zone, tech, fuel) the fleet lacked
  data_build/extracted/committed_report.csv           what became of every GEM row, and why

RUN ORDER. Fourth of the fleet chain: build_fleet.py writes the fleet, build_costs.py
its costs, build_hydro.py its availability, this script lays the units under
construction on top of the three, and build_operating_vre.py, which imports its
helpers, adds the operating solar and wind after it. It is idempotent: the units it adds are named in
the mapping and dropped before being added again, and the rows it replaces are set,
not incremented.

WHAT COMMITTED MEANS. EPM reads Status 2 as a build the model must make: vBuild is
fixed to the capacity in the start year (main.gms, the committed block), the unit
then runs like any other, and its Capex enters the objective. Status 1 is existing,
fixed from StYr at no cost, which is how the 2020 table carried several plants that
were and still are under construction: Dasu from 2023, Diamer Basha from 2024,
Kambarata-1 from 2032. Those rows are turned to Status 2 at GEM's date, and the
units GEM holds under construction that the table did not know are added. A fourth
action, candidate, handles a row like replace but writes Status 3: the unit is dated
and sized from GEM and priced by the row, and the model chooses whether to build it.
Kambarata-1 is the one case, decision of 8 November 2026: no financial close and a
World Bank-led preparation, so the model tests the dam instead of being told to build
it; a run with it committed is a scenario.

THE SOURCE. Global Energy Monitor's Global Integrated Power Tracker, the release
held locally, with one row per unit or phase, a status, a capacity, a start year, a
province and often a city. Only the status 'construction' is read: announced,
pre-permit and permitted projects are candidates for the model to choose, and
'construction' is the one status that means concrete poured. The 60 rows of the
seven countries are each decided by hand in committed_plants.csv: skip, with the
reason; add, with the model unit name and where its costs come from; replace,
naming the fleet row the project already stands behind; or candidate, the same row
made a Status 3 candidate from GEM's date instead of a forced build.

THE RULES. The technology follows GEM's type and technology columns: combined cycle
is CCGT on gas, gas turbine GT, a steam turbine CHP or ST on gas by GEM's CHP flag,
internal combustion ICE, coal CHP or ST by the same flag and Coal_KAZ_S in the
southern Kazakh zone, hydropower HY, solar PV, wind WT, nuclear ST on UR; the
mapping may override the pair, which it does once, Bishkekselmash's engines being
carried as a gas turbine because pTechFuel has no ICE/Gas pair. The zone is GEM's
city if gem_zones.csv names it, else its province, else the country's default row;
a replaced row keeps the zone the table gave it. The start year is GEM's, floored at
2027 since a unit still under construction in August 2026 is not in service in 2026,
2028 when GEM gives none, and the mapping may set it; a year that is not a model year
moves to the next one (next_model_year), since EPM forces a committed unit in the
model year equal to its StYr and in no other (main.gms:767). The
capacity is GEM's unless the mapping says otherwise. Every column that is not the
unit's own, costs, heat rate, life, ramp rates, is copied from the unit named in
cost_from: the zone's generic candidate of the same pair for thermal and renewable
units, or 'zone_median', the zone's Status 3 candidate of the same pair whose Capex
is the median of them, for hydro, where every plant has its own number and the
generic candidate none. A replaced row keeps its costs unless cost_from is given.
The availability of a thermal unit added is the pair's rate in availability.csv, a
new unit having no derating; a solar or wind unit is 1 in every season, the profile
doing the work; a hydro unit copies the seasonal row of the plant named in
availability_from, which must be given.

THE CHECK. With --gem, every unit under construction in the seven countries must
have a row in the mapping, or the script stops and names the missing ones; and the
capacity and start year of every mapped unit are compared to the release, the
differences going into the report's gem_check column. The tracker is downloaded
data: the script runs under python -I when it reads it, and imports nothing from it.
"""

import argparse
import csv
import io
import os
import re
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

COUNTRIES = ["Afghanistan", "Kazakhstan", "Kyrgyzstan", "Pakistan", "Tajikistan",
             "Turkmenistan", "Uzbekistan"]

# The columns a committed unit owns. Everything else in the fleet, Life, HeatRate,
# Capex, FOMperMW, VOM, the ramp and commitment columns, is copied from cost_from.
OWN = ["g", "z", "tech", "fuel", "Status", "StYr", "RetrYr", "Capacity", "UnitSize",
       "BuildLimitperYear", "DescreteCap"]

FIRST_YEAR = 2027     # under construction in August 2026: not in service in 2026
DEFAULT_YEAR = 2028   # when GEM gives no start year
LAST_YEAR = 2051      # RetrYr cap: past any horizon this model runs, so "never retires"
COMBUSTIBLE = {"Gas", "Coal", "Coal_KAZ_S", "HFO", "LNG", "UR"}
VARIABLE = {"PV", "WT"}

GEM_SHEET = "Power facilities"
GEM_COLUMNS = {"id": "GEM unit/phase ID", "country": "Country/area", "status": "Status",
               "mw": "Capacity (MW)", "start": "Start year"}

REPORT = ["gem_id", "country", "plant", "unit", "gem_mw", "gem_start", "action", "g", "z",
          "tech", "fuel", "capacity", "start_year", "capex", "cost_from",
          "availability_from", "zone_from", "gem_check", "reason"]


def read_csv(path):
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def write_csv(path, header, rows):
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def index(header):
    return {name: j for j, name in enumerate(header)}


def records(path):
    header, rows = read_csv(path)
    return [OrderedDict(zip(header, r)) for r in rows]


def number(text):
    """A capacity or a year as a string the fleet can carry: no trailing zeros."""
    v = float(text)
    return ("%.4f" % v).rstrip("0").rstrip(".") if v != int(v) else str(int(v))


def place_key(place):
    """GEM writes Sughd Region, Sughd Province, Aqmola Oblysy and Karachi Division: the
    suffix goes."""
    key = place.strip().lower().replace("-", " ")
    key = re.sub(r"\b(region|province|oblast|oblysy|city|division)\b", " ", key)
    return " ".join(key.split())


def gem_pair(gem_type, gem_tech, gem_chp, zone):
    """The model's (tech, fuel) for a GEM unit, from its type, technology and CHP flag."""
    kind = gem_type.strip().lower()
    tech = gem_tech.strip().lower()
    chp = gem_chp.strip().lower() == "yes"
    if kind == "oil/gas":
        if "combined cycle" in tech:
            return "CCGT", "Gas"
        if "gas turbine" in tech:
            return "GT", "Gas"
        if "steam turbine" in tech:
            return ("CHP" if chp else "ST"), "Gas"
        if "internal combustion" in tech:
            return "ICE", "Gas"
        raise ValueError("no model technology for an oil/gas unit of technology %r: "
                         "name tech and fuel in the mapping" % gem_tech)
    if kind == "coal":
        return ("CHP" if chp else "ST"), ("Coal_KAZ_S" if zone == "KAZ_S" else "Coal")
    if kind == "hydropower":
        return "HY", "Water"
    if kind == "utility-scale solar":
        return "PV", "Solar"
    if kind == "wind":
        return "WT", "Wind"
    if kind == "nuclear":
        return "ST", "UR"
    raise ValueError("no model technology for GEM type %r: skip the unit in the mapping "
                     "or name tech and fuel" % gem_type)


def zone_lookup(zones, country, *places):
    """The zone of a GEM unit: the first of its places the table names, city then
    province here, city, district then province in build_operating_vre.py, else the
    country's * row. Returns the zone and where it came from."""
    table = zones.get(country)
    if table is None:
        raise KeyError("gem_zones.csv has no row for %s" % country)
    for place in places:
        key = place_key(place)
        if key and key in table:
            return table[key], "gem_zones:" + place.strip()
    if "*" in table:
        return table["*"], "gem_zones:*"
    raise KeyError("gem_zones.csv places none of %r in %s and has no * row"
                   % (places, country))


def next_model_year(year, years):
    """The first model year at or after a commissioning year.

    The model runs every second year from 2026. A unit commissioned in 2027 runs its
    first full model year in 2028, and EPM forces a committed unit only in the model
    year equal to its StYr (main.gms:767), so a StYr that is not a model year would let
    the unit go unbuilt. A year before the first model year is returned unchanged
    (the unit is existing), and so is a year past the last one (it never enters).
    """
    later = [y for y in sorted(years) if y >= year]
    if year <= min(years) or not later:
        return year
    return later[0]


def start_year(gem_start, override, years, g):
    """The source's start year, then the model year it is carried in."""
    if override.strip():
        year = int(override)
    elif gem_start.strip():
        year = max(int(float(gem_start)), FIRST_YEAR)
    else:
        year = DEFAULT_YEAR
    return next_model_year(year, years)


def retire_year(start, life):
    return min(start + int(float(life)), LAST_YEAR)


def cost_source(fleet, by_g, cost_from, zone, tech, fuel, col):
    """The fleet row whose non-own columns a unit copies: a named unit, or the zone's
    Status 3 candidate of the pair with the median Capex of them."""
    if cost_from == "zone_median":
        cands = [r for r in fleet
                 if r[col["z"]] == zone and r[col["Status"]] == "3"
                 and r[col["tech"]] == tech and r[col["fuel"]] == fuel
                 and float(r[col["Capex"]] or 0) > 0]
        if not cands:
            raise KeyError("no Status 3 %s/%s candidate with a Capex in %s to take the "
                           "median of" % (tech, fuel, zone))
        cands.sort(key=lambda r: float(r[col["Capex"]]))
        pick = cands[(len(cands) - 1) // 2]
        return pick, "zone_median:" + pick[col["g"]]
    if cost_from not in by_g:
        raise KeyError("cost_from names %s, which is not in the fleet" % cost_from)
    return by_g[cost_from], cost_from


def rate_lookup(rates, tech, fuel):
    for key in ((tech, fuel), (tech, "*"), ("*", fuel), ("*", "*")):
        if key in rates:
            return rates[key]
    raise KeyError("availability.csv has no rate for %s/%s" % (tech, fuel))


def read_gem(path, columns=GEM_COLUMNS):
    """The tracker's rows as dicts of the columns the mapping names, GEM_COLUMNS here
    and a longer list in build_operating_vre.py, from the xlsx or a csv cut keeping
    GEM's column names. Downloaded data: values only, no code."""
    if path.lower().endswith(".xlsx"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[GEM_SHEET]
        rows = ws.iter_rows(values_only=True)
        header = ["" if v is None else str(v) for v in next(rows)]
        body = (["" if v is None else str(v) for v in r] for r in rows)
    else:
        header, body = read_csv(path)
    col = index(header)
    missing = [name for name in columns.values() if name not in col]
    if missing:
        raise KeyError("the GEM file lacks the columns %s" % ", ".join(missing))
    out = []
    for r in body:
        if len(r) < len(header):
            continue
        rec = {k: r[col[name]].strip() for k, name in columns.items()}
        if rec["start"].lower() in ("not found", "unknown", "n/a"):
            rec["start"] = ""
        out.append(rec)
    return out


def same(a, b):
    """Two cells agree when they are the same number, 40 and 40.0, or the same text."""
    if not a.strip() and not b.strip():
        return True
    try:
        return number(a) == number(b)
    except ValueError:
        return a.strip() == b.strip()


def check_gem(path, specs, report, col):
    """Every unit under construction in the seven countries must be in the mapping;
    the mapped units are compared to the release on capacity and start year."""
    gem = {r["id"]: r for r in read_gem(path)
           if r["country"] in COUNTRIES and r["status"].lower() == "construction"}
    mapped = {s["gem_id"] for s in specs}
    unmapped = sorted(set(gem) - mapped)
    if unmapped:
        lines = ["%s %s %s MW %s" % (i, gem[i]["country"], gem[i]["mw"], gem[i]["start"])
                 for i in unmapped]
        raise KeyError("%d units under construction have no row in committed_plants.csv:\n"
                       "  %s" % (len(unmapped), "\n  ".join(lines)))
    for row in report:
        gid = row[col["gem_id"]]
        notes = []
        if gid not in gem:
            notes.append("not under construction in this release")
        else:
            g = gem[gid]
            if not same(g["mw"], row[col["gem_mw"]]):
                notes.append("GEM capacity %s" % g["mw"])
            if not same(g["start"], row[col["gem_start"]]):
                notes.append("GEM start %s" % (g["start"] or "none"))
        row[col["gem_check"]] = "; ".join(notes) if notes else "ok"
    return len(gem)


def main():
    ap = argparse.ArgumentParser(description="Commit the plants under construction.")
    ap.add_argument("--target", default=os.path.join("epm", "input", "data_casa"))
    ap.add_argument("--gem", default=None,
                    help="the GEM Global Integrated Power Tracker, xlsx or csv, to check "
                         "the mapping against; run under python -I when given")
    args = ap.parse_args()

    maps = os.path.join(HERE, "mappings")
    extracted = os.path.join(HERE, "extracted")
    target = os.path.join(REPO, args.target)

    specs = records(os.path.join(maps, "committed_plants.csv"))
    zones = {}
    for r in records(os.path.join(maps, "gem_zones.csv")):
        key = r["place"].strip() if r["place"].strip() == "*" else place_key(r["place"])
        zones.setdefault(r["country"], {})[key] = r["zone"]
    rates = {(r["tech"], r["fuel"]): r["availability"]
             for r in records(os.path.join(maps, "availability.csv"))}

    years = {int(r[0]) for r in read_csv(os.path.join(target, "y.csv"))[1] if r[0].strip()}
    model_zones = dict(read_csv(os.path.join(target, "zcmap.csv"))[1])
    techfuel = {(r[0], r[1]) for r in read_csv(os.path.join(target, "pTechFuel.csv"))[1]}
    priced = {(r[0], r[1]) for r in read_csv(os.path.join(extracted, "pFuelPrice.csv"))[1]}

    fleet_path = os.path.join(extracted, "pGenDataInput.csv")
    header, fleet = read_csv(fleet_path)
    col = index(header)
    avail_path = os.path.join(extracted, "pAvailabilityCustom.csv")
    aheader, avail = read_csv(avail_path)
    traj_path = os.path.join(extracted, "pCapexTrajectoriesDefault.csv")
    theader, traj = read_csv(traj_path)

    # Idempotence: what this script added last time goes before it is added again.
    added_names = {s["g"] for s in specs if s["action"] == "add"}
    fleet = [r for r in fleet if r[col["g"]] not in added_names]
    avail = [r for r in avail if r[0] not in added_names]
    by_g = {r[col["g"]]: r for r in fleet}
    by_av = {r[0]: r for r in avail}
    triples = {(r[0], r[1], r[2]) for r in traj}

    report = []
    totals = {}   # country -> [committed units, MW added, MW on replaced rows, skipped units,
                  #             skipped MW, MW made a candidate]
    seen = set()
    for s in specs:
        action = s["action"].strip()
        if action not in ("skip", "add", "replace", "candidate"):
            raise ValueError("%s: action must be skip, add, replace or candidate, not %r"
                             % (s["gem_id"], action))
        if s["gem_id"] in seen:
            raise ValueError("%s appears twice in committed_plants.csv" % s["gem_id"])
        seen.add(s["gem_id"])
        country = s["country"].strip()
        if country not in COUNTRIES:
            raise ValueError("%s: %s is not one of the seven countries" % (s["gem_id"], country))
        tot = totals.setdefault(country, [0, 0.0, 0.0, 0, 0.0, 0.0])
        line = dict((k, "") for k in REPORT)
        line.update(gem_id=s["gem_id"], country=country, plant=s["plant"], unit=s["unit"],
                    gem_mw=s["gem_mw"], gem_start=s["gem_start"], action=action,
                    reason=s["reason"])

        if action == "skip":
            try:
                line["z"], line["zone_from"] = zone_lookup(zones, country, s["gem_city"],
                                                           s["gem_province"])
            except KeyError:
                line["z"], line["zone_from"] = "", "unplaced"
            tot[3] += 1
            tot[4] += float(s["gem_mw"] or 0)
            report.append([line[k] for k in REPORT])
            continue

        g = s["g"].strip()
        if not g:
            raise ValueError("%s: %s needs a unit name in g" % (s["gem_id"], action))

        if action == "add":
            if g in by_g:
                raise ValueError("%s: %s is already in the fleet; use replace" % (s["gem_id"], g))
            if s["z"].strip():
                zone, zone_from = s["z"].strip(), "mapping"
            else:
                zone, zone_from = zone_lookup(zones, country, s["gem_city"], s["gem_province"])
            if zone == "out":
                raise ValueError("%s: %s falls outside the modelled zones (%s); skip it"
                                 % (s["gem_id"], g, zone_from))
            if zone not in model_zones:
                raise KeyError("%s: zone %s is not in zcmap.csv" % (s["gem_id"], zone))
            tech, fuel = gem_pair(s["gem_type"], s["gem_technology"], s["gem_chp"], zone)
            if s["tech"].strip() or s["fuel"].strip():
                tech, fuel = s["tech"].strip() or tech, s["fuel"].strip() or fuel
            if (tech, fuel) not in techfuel:
                raise KeyError("%s: %s/%s is not a pair of pTechFuel" % (s["gem_id"], tech, fuel))
            if fuel in COMBUSTIBLE and (model_zones[zone], fuel) not in priced:
                raise KeyError("%s: no price for %s in %s (pFuelPrice.csv)"
                               % (s["gem_id"], fuel, model_zones[zone]))
            year = start_year(s["gem_start"], s["start_year"], years, g)
            capacity = number(s["capacity"] or s["gem_mw"])
            src, cost_from = cost_source(fleet, by_g, s["cost_from"].strip(), zone, tech, fuel, col)
            if src[col["tech"]] != tech or src[col["fuel"]] != fuel:
                raise ValueError("%s: cost_from %s is %s/%s, the unit %s/%s"
                                 % (s["gem_id"], cost_from, src[col["tech"]], src[col["fuel"]], tech, fuel))
            own = {"g": g, "z": zone, "tech": tech, "fuel": fuel, "Status": "2",
                   "StYr": str(year), "RetrYr": str(retire_year(year, src[col["Life"]])),
                   "Capacity": capacity, "UnitSize": "0", "BuildLimitperYear": capacity,
                   "DescreteCap": "0"}
            row = [own[name] if name in own else src[col[name]] for name in header]
            fleet.append(row)
            by_g[g] = row

            av_from = s["availability_from"].strip()
            if av_from:
                if av_from not in by_av:
                    raise KeyError("%s: availability_from %s has no row in pAvailabilityCustom.csv"
                                   % (s["gem_id"], av_from))
                avail.append([g] + by_av[av_from][1:])
            elif tech in VARIABLE:
                avail.append([g] + ["1"] * (len(aheader) - 1))
            elif tech == "HY":
                raise ValueError("%s: a hydro unit needs availability_from, the plant whose "
                                 "seasons it follows" % s["gem_id"])
            else:
                avail.append([g] + [rate_lookup(rates, tech, fuel)] * (len(aheader) - 1))
            if (zone, tech, fuel) not in triples:
                traj.append([zone, tech, fuel] + ["1"] * (len(theader) - 3))
                triples.add((zone, tech, fuel))

            tot[0] += 1
            tot[1] += float(capacity)
            line.update(g=g, z=zone, tech=tech, fuel=fuel, capacity=capacity, start_year=str(year),
                        capex=row[col["Capex"]], cost_from=cost_from, availability_from=av_from,
                        zone_from=zone_from)

        else:   # replace, or candidate
            if g not in by_g:
                raise KeyError("%s: replace names %s, which is not in the fleet" % (s["gem_id"], g))
            row = by_g[g]
            zone = row[col["z"]]
            zone_from = "fleet"
            try:
                gem_zone, where = zone_lookup(zones, country, s["gem_city"], s["gem_province"])
                if gem_zone != zone:
                    zone_from = "fleet, GEM would say %s (%s)" % (gem_zone, where)
            except KeyError:
                pass
            tech, fuel = row[col["tech"]], row[col["fuel"]]
            if s["tech"].strip() or s["fuel"].strip():
                tech, fuel = s["tech"].strip() or tech, s["fuel"].strip() or fuel
                if (tech, fuel) not in techfuel:
                    raise KeyError("%s: %s/%s is not a pair of pTechFuel" % (s["gem_id"], tech, fuel))
            year = start_year(s["gem_start"], s["start_year"], years, g)
            capacity = number(s["capacity"] or s["gem_mw"])
            cost_from = s["cost_from"].strip()
            if cost_from:
                src, cost_from = cost_source(fleet, by_g, cost_from, zone, tech, fuel, col)
                for name in header:
                    if name not in OWN:
                        row[col[name]] = src[col[name]]
            else:
                cost_from = "kept"
            row[col["tech"]], row[col["fuel"]] = tech, fuel
            row[col["Status"]] = "3" if action == "candidate" else "2"
            row[col["StYr"]] = str(year)
            row[col["RetrYr"]] = str(retire_year(year, row[col["Life"]]))
            row[col["Capacity"]] = capacity
            row[col["BuildLimitperYear"]] = capacity
            if action == "candidate":
                tot[5] += float(capacity)
            else:
                tot[0] += 1
                tot[2] += float(capacity)
            line.update(g=g, z=zone, tech=tech, fuel=fuel, capacity=capacity, start_year=str(year),
                        capex=row[col["Capex"]], cost_from=cost_from, zone_from=zone_from)

        report.append([line[k] for k in REPORT])

    rcol = index(REPORT)
    gem_rows = None
    if args.gem:
        gem_rows = check_gem(args.gem, specs, report, rcol)

    write_csv(fleet_path, header, fleet)
    write_csv(avail_path, aheader, avail)
    write_csv(traj_path, theader, traj)
    write_csv(os.path.join(extracted, "committed_report.csv"), REPORT, report)

    print("fleet units          %d" % len(fleet))
    print("committed (Status 2) %d" % sum(1 for r in fleet if r[col["Status"]] == "2"))
    print("availability rows    %d" % len(avail))
    print("trajectory rows      %d" % len(traj))
    if gem_rows is not None:
        print("GEM construction     %d rows in the seven countries, all mapped" % gem_rows)
        flagged = [r for r in report if r[rcol["gem_check"]] not in ("ok", "")]
        print("GEM differences      %d rows, see committed_report.csv" % len(flagged))
    print("")
    print("country       units  MW added  MW replaced  skipped units  skipped MW  candidate MW")
    for country in COUNTRIES:
        t = totals.get(country, [0, 0.0, 0.0, 0, 0.0, 0.0])
        print("%-13s %5d %9.1f %12.1f %14d %11.1f %13.1f"
              % (country, t[0], t[1], t[2], t[3], t[4], t[5]))


if __name__ == "__main__":
    main()
