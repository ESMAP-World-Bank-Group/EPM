# -*- coding: utf-8 -*-
"""Lay the units the national plans name on the fleet: operating units GEM misses,
committed projects not yet under construction, named candidates and storage.

Usage, from the repository root, after build_operating_dispatchable.py:

    python data_build/build_planned.py

Reads:
  data_build/mappings/planned_units.csv       one row per unit added: add (a generator) or storage
  data_build/mappings/planned_overrides.csv   cells set on any unit once every unit is in place
  data_build/mappings/availability.csv        (tech, fuel) -> availability of a thermal unit added
  data_build/extracted/pGenDataInput.csv      the fleet as build_operating_dispatchable.py left it
  data_build/extracted/pAvailabilityCustom.csv
  data_build/extracted/pStorageDataInput.csv
  data_build/extracted/pCapexTrajectoriesDefault.csv
  data_build/extracted/pFuelPrice.csv         every fuel added must have a price in its country
  <target>/pTechFuel.csv, <target>/y.csv, <target>/zcmap.csv

Writes:
  data_build/extracted/pGenDataInput.csv, pAvailabilityCustom.csv, pStorageDataInput.csv,
  pCapexTrajectoriesDefault.csv, rewritten
  data_build/extracted/planned_report.csv     every unit added and every cell set, with its source

WHY A FIFTH FLEET SCRIPT. build_committed.py reads GEM's construction status and nothing
else, build_operating_vre.py and build_operating_dispatchable.py GEM's operating units.
The national books say more: Uzbekistan's assumption book lists the solar, wind and
batteries in service and those with financial close, Kazakhstan's project list the
4 GW of wind with signed agreements, the Kyrgyz ministry the plants it has committed,
the Rogun databook the Tajik candidates with their costs. Those units are written here,
one row each with its source, on top of the GEM layers, and the cells a later source
contradicts on any unit, a GEM unit included, are set in planned_overrides.csv: a GEM
unit does not exist yet when build_fleet.py applies unit_overrides.csv.

THE RULES.
  status 1, existing: StYr is the source's commissioning year, no Capex is charged
    unless the row gives one, and RetrYr is the row's or StYr plus the life copied.
  status 2, committed: EPM builds the unit in the model year equal to its StYr
    (main.gms:767). StYr is the later of the source's year and earliest_year, the floor
    the row states (the source year for a unit under construction, 2026 plus the Rogun
    databook's lead time for one that is not), moved to the next model year.
  status 3, candidate: the same StYr, the first year the model may build it, and
    BuildLimitperYear equal to the capacity.
  Every column the unit does not own is copied from cost_from, a fleet unit of the same
  pair or 'zone_median' (build_committed.cost_source); capex, heat_rate and life, when
  given, replace the copied value. The availability of a solar or wind unit is 1 in
  every season, the profile doing the work; a hydro unit copies the row of
  availability_from, which must be given; a thermal unit takes availability_from when
  given, else the pair's rate in availability.csv.
  storage rows copy the storage unit named in cost_from, a battery candidate, with the
  row's capacity, duration_h, status and years; CapacityMWh is left empty, as in
  build_fleet.py, because input_verification.py refuses a unit that states both a
  duration and an energy and the model computes Capacity x StorageDuration itself. A
  storage unit is available in every season.
  A new (zone, tech, fuel) gets a flat pCapexTrajectoriesDefault row, as in
  build_committed.py.

IDEMPOTENT. The units named in planned_units.csv are dropped from the four tables
before they are added again, so a second run writes the same tables.
"""

import argparse
import os

from build_committed import (COMBUSTIBLE, VARIABLE, cost_source, index, next_model_year,
                             number, rate_lookup, read_csv, records, retire_year, write_csv)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

FIRST_YEAR = 2027   # a unit not in service in November 2026 does not run in 2026

REPORT = ["kind", "g", "country", "z", "tech", "fuel", "status", "capacity", "energy_mwh",
          "source_year", "earliest_year", "StYr", "RetrYr", "capex", "cost_from",
          "availability_from", "column", "was", "now", "source", "note"]


def model_start(status, source_year, earliest, years, g):
    """The StYr of a unit: the source year for an existing one, else the later of the
    source year and the stated floor, on the next model year."""
    year = int(source_year)
    if status == "1":
        return year
    floor = int(earliest) if earliest.strip() else FIRST_YEAR
    start = next_model_year(max(year, floor, FIRST_YEAR), years)
    if start > max(years):
        raise ValueError("%s: StYr %d is past the horizon; leave the unit out" % (g, start))
    return start


def main():
    ap = argparse.ArgumentParser(description="Add the units the national plans name.")
    ap.add_argument("--target", default=os.path.join("epm", "input", "data_casa"))
    args = ap.parse_args()

    maps = os.path.join(HERE, "mappings")
    extracted = os.path.join(HERE, "extracted")
    target = os.path.join(REPO, args.target)

    specs = records(os.path.join(maps, "planned_units.csv"))
    overrides = records(os.path.join(maps, "planned_overrides.csv"))
    rates = {(r["tech"], r["fuel"]): r["availability"]
             for r in records(os.path.join(maps, "availability.csv"))}
    years = {int(r[0]) for r in read_csv(os.path.join(target, "y.csv"))[1] if r[0].strip()}
    model_zones = dict(read_csv(os.path.join(target, "zcmap.csv"))[1])
    techfuel = {(r[0], r[1]) for r in read_csv(os.path.join(target, "pTechFuel.csv"))[1]}
    priced = {(r[0], r[1]) for r in read_csv(os.path.join(extracted, "pFuelPrice.csv"))[1]}

    paths = {k: os.path.join(extracted, k + ".csv") for k in
             ("pGenDataInput", "pAvailabilityCustom", "pStorageDataInput",
              "pCapexTrajectoriesDefault")}
    header, fleet = read_csv(paths["pGenDataInput"])
    aheader, avail = read_csv(paths["pAvailabilityCustom"])
    sheader, stor = read_csv(paths["pStorageDataInput"])
    theader, traj = read_csv(paths["pCapexTrajectoriesDefault"])
    col, scol = index(header), index(sheader)

    names = [s["g"].strip() for s in specs]
    dup = sorted({g for g in names if names.count(g) > 1})
    if dup:
        raise ValueError("planned_units.csv names %s twice" % ", ".join(dup))
    mine = set(names)
    fleet = [r for r in fleet if r[col["g"]] not in mine]
    avail = [r for r in avail if r[0] not in mine]
    stor = [r for r in stor if r[scol["g"]] not in mine]
    by_g = {r[col["g"]]: r for r in fleet}
    by_av = {r[0]: r for r in avail}
    by_st = {r[scol["g"]]: r for r in stor}
    clash = sorted(mine & (set(by_g) | set(by_st)))
    if clash:
        raise ValueError("planned_units.csv adds units already in the fleet: %s" % ", ".join(clash))
    triples = {(r[0], r[1], r[2]) for r in traj}

    report = []
    for s in specs:
        kind, g = s["action"].strip(), s["g"].strip()
        status, zone = s["status"].strip(), s["z"].strip()
        if kind not in ("add", "storage"):
            raise ValueError("%s: action must be add or storage, not %r" % (g, kind))
        if status not in ("1", "2", "3"):
            raise ValueError("%s: status must be 1, 2 or 3" % g)
        if zone not in model_zones:
            raise KeyError("%s: zone %s is not in zcmap.csv" % (g, zone))
        if not s["source"].strip():
            raise ValueError("%s: every planned unit names its source" % g)
        capacity = number(s["capacity"])
        start = model_start(status, s["source_year"], s["earliest_year"], years, g)
        line = dict((k, "") for k in REPORT)
        line.update(kind=kind, g=g, country=s["country"], z=zone, status=status,
                    capacity=capacity, source_year=s["source_year"],
                    earliest_year=s["earliest_year"], StYr=str(start), source=s["source"],
                    note=s["note"])

        if kind == "storage":
            src_g = s["cost_from"].strip()
            if src_g not in by_st:
                raise KeyError("%s: cost_from %s is not a storage unit" % (g, src_g))
            src = by_st[src_g]
            hours = float(s["duration_h"])
            row = list(src)
            life = s["life"].strip() or src[scol["Life"]]
            retire = s["retire_year"].strip() or str(retire_year(start, life))
            own = {"g": g, "z": zone, "Status": status, "StYr": str(start), "RetrYr": retire,
                   "Life": life, "Capacity": capacity, "StorageDuration": number(str(hours)),
                   "CapacityMWh": "",
                   "BuildLimitperYear": capacity if status == "3" else ""}
            for name, value in own.items():
                row[scol[name]] = value
            if s["capex"].strip():
                row[scol["Capex"]] = s["capex"].strip()
            stor.append(row)
            by_st[g] = row
            avail.append([g] + ["1"] * (len(aheader) - 1))
            tech, fuel = src[scol["tech"]], src[scol["f"]]
            line.update(tech=tech, fuel=fuel, energy_mwh=number(str(float(capacity) * hours)),
                        RetrYr=retire, capex=row[scol["Capex"]], cost_from=src_g,
                        availability_from="1 in every season")
        else:
            tech, fuel = s["tech"].strip(), s["fuel"].strip()
            if (tech, fuel) not in techfuel:
                raise KeyError("%s: %s/%s is not a pair of pTechFuel" % (g, tech, fuel))
            if fuel in COMBUSTIBLE and (model_zones[zone], fuel) not in priced:
                raise KeyError("%s: no price for %s in %s" % (g, fuel, model_zones[zone]))
            src, cost_from = cost_source(fleet, by_g, s["cost_from"].strip(), zone, tech,
                                         fuel, col)
            if (src[col["tech"]], src[col["fuel"]]) != (tech, fuel):
                raise ValueError("%s: cost_from %s is %s/%s, the unit %s/%s"
                                 % (g, cost_from, src[col["tech"]], src[col["fuel"]], tech, fuel))
            life = s["life"].strip() or src[col["Life"]]
            retire = s["retire_year"].strip() or str(retire_year(start, life))
            # RetrYr is the last year a unit runs (main.gms:882 with fEnableEconomicRetirement = 0)
            if status == "1" and int(retire) < min(years):
                raise ValueError("%s: retires in %s, before the first model year" % (g, retire))
            own = {"g": g, "z": zone, "tech": tech, "fuel": fuel, "Status": status,
                   "StYr": str(start), "RetrYr": retire, "Capacity": capacity,
                   "UnitSize": "0", "BuildLimitperYear": capacity, "DescreteCap": "0"}
            row = [own[n] if n in own else src[col[n]] for n in header]
            row[col["Life"]] = life
            if s["capex"].strip():
                row[col["Capex"]] = s["capex"].strip()
            elif status == "1":
                row[col["Capex"]] = "0"
            if s["heat_rate"].strip():
                row[col["HeatRate"]] = s["heat_rate"].strip()
            fleet.append(row)
            by_g[g] = row

            av_from = s["availability_from"].strip()
            if av_from:
                if av_from not in by_av:
                    raise KeyError("%s: availability_from %s has no row" % (g, av_from))
                avail.append([g] + by_av[av_from][1:])
            elif tech in VARIABLE:
                avail.append([g] + ["1"] * (len(aheader) - 1))
                av_from = "1 in every season"
            elif tech == "HY":
                raise ValueError("%s: a hydro unit needs availability_from" % g)
            else:
                avail.append([g] + [rate_lookup(rates, tech, fuel)] * (len(aheader) - 1))
                av_from = "availability.csv"
            by_av[g] = avail[-1]
            if (zone, tech, fuel) not in triples:
                traj.append([zone, tech, fuel] + ["1"] * (len(theader) - 3))
                triples.add((zone, tech, fuel))
            line.update(tech=tech, fuel=fuel, RetrYr=retire, capex=row[col["Capex"]],
                        cost_from=cost_from, availability_from=av_from)
        report.append([line[k] for k in REPORT])

    # ---- the cells a later source contradicts, on any unit --------------------------
    dropped = set()
    for o in overrides:
        g, column, value = o["g"].strip(), o["column"].strip(), o["value"].strip()
        line = dict((k, "") for k in REPORT)
        line.update(kind="override", g=g, column=column, now=value, source=o["source"],
                    note=o["note"])
        if not o["source"].strip():
            raise ValueError("planned_overrides.csv: %s %s names no source" % (g, column))
        if g in by_g:
            row, hcol = by_g[g], col
        elif g in by_st:
            row, hcol = by_st[g], scol
        else:
            raise KeyError("planned_overrides.csv names %s, which is in no table" % g)
        line.update(z=row[hcol["z"]], status=row[hcol["Status"]])
        if column == "drop":
            dropped.add(g)
            line["was"] = row[hcol["Capacity"]]
        else:
            if column not in hcol:
                raise KeyError("planned_overrides.csv: no column %s for %s" % (column, g))
            line["was"] = row[hcol[column]]
            row[hcol[column]] = value
        report.append([line[k] for k in REPORT])
    fleet = [r for r in fleet if r[col["g"]] not in dropped]
    stor = [r for r in stor if r[scol["g"]] not in dropped]
    avail = [r for r in avail if r[0] not in dropped]

    # ---- checks on the fleet as written ---------------------------------------------
    # An override of z, tech or fuel can give a unit a triple no row above has seen, so
    # the checks made on the added units are made again on the whole fleet: the pair is
    # one of pTechFuel, a combustible fuel has a price in the country, and the triple has
    # a capex trajectory, flat like the others when DeCA gives no curve for it
    # (input_treatment.py refuses a generator whose triple has no row).
    for r in fleet:
        g, zone = r[col["g"]], r[col["z"]].strip()
        tech, fuel = r[col["tech"]].strip(), r[col["fuel"]].strip()
        if (tech, fuel) not in techfuel:
            raise KeyError("%s: %s/%s is not a pair of pTechFuel" % (g, tech, fuel))
        if fuel in COMBUSTIBLE and (model_zones[zone], fuel) not in priced:
            raise KeyError("%s: no price for %s in %s" % (g, fuel, model_zones[zone]))
        if (zone, tech, fuel) not in triples:
            traj.append([zone, tech, fuel] + ["1"] * (len(theader) - 3))
            triples.add((zone, tech, fuel))
    for rows, c in ((fleet, col), (stor, scol)):
        for r in rows:
            year = int(float(r[c["StYr"]]))
            if r[c["Status"]] == "2" and year > min(years) and year not in years:
                raise ValueError("%s: committed StYr %d is not a model year" % (r[c["g"]], year))
    have = {r[0] for r in avail}
    missing = [g for g in mine - dropped if g not in have]
    if missing:
        raise KeyError("no availability row for %s" % ", ".join(sorted(missing)))

    write_csv(paths["pGenDataInput"], header, fleet)
    write_csv(paths["pAvailabilityCustom"], aheader, avail)
    write_csv(paths["pStorageDataInput"], sheader, stor)
    write_csv(paths["pCapexTrajectoriesDefault"], theader, traj)
    write_csv(os.path.join(extracted, "planned_report.csv"), REPORT, report)

    print("planned units   %d (%d generators, %d storage)"
          % (len(specs), sum(1 for s in specs if s["action"] == "add"),
             sum(1 for s in specs if s["action"] == "storage")))
    print("overrides       %d cells, %d units dropped" % (len(overrides) - len(dropped), len(dropped)))
    print("")
    print("country       status  tech      MW")
    tot = {}
    for s in specs:
        key = (s["country"], s["status"], "BESS" if s["action"] == "storage" else s["tech"])
        tot[key] = tot.get(key, 0.0) + float(s["capacity"])
    for (country, status, tech), mw in sorted(tot.items()):
        print("%-13s %6s  %-6s %8.1f" % (country, status, tech, mw))


if __name__ == "__main__":
    main()
