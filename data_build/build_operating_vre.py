# -*- coding: utf-8 -*-
"""Add the operating solar and wind farms the fleet lacks.

Usage, from the repository root, after build_committed.py and before build_trade.py:

    python -I data_build/build_operating_vre.py --gem <the GEM tracker, xlsx or a csv cut of it>

Reads:
  data_build/mappings/operating_vre.csv           the hand decisions: pool, duplicate, skip, zone, start_year
  data_build/mappings/gem_zones.csv               GEM city, district or province -> model zone, one * default per country
  data_build/extracted/pGenDataInput.csv          the fleet as build_committed.py left it
  data_build/extracted/pAvailabilityCustom.csv    one row per fleet unit
  data_build/extracted/pCapexTrajectoriesDefault.csv
  <target>/pTechFuel.csv, <target>/y.csv, <target>/zcmap.csv   the model's pairs, years and zones
  --gem, required: the Global Energy Monitor Global Integrated Power Tracker, xlsx or csv

Writes:
  data_build/extracted/pGenDataInput.csv              rewritten with the operating units added
  data_build/extracted/pAvailabilityCustom.csv        one row appended per unit added
  data_build/extracted/pCapexTrajectoriesDefault.csv  a flat row appended per (zone, tech, fuel) the fleet lacked
  data_build/extracted/operating_vre_report.csv       what became of every GEM row, and why

RUN ORDER. After build_committed.py, whose helpers it imports, and before
build_trade.py. It is idempotent: the units it adds carry a _gem suffix and are
dropped before being added again.

WHAT IT ADDS. The 2020 table carried almost no solar or wind: Quaid-e-Azam and the
Sindh wind aggregates in Pakistan, one Kazakh plant, four Afghan units, nothing in
Uzbekistan, where 4.1 GW ran by 2026. GEM holds 320 operating solar and wind units in
the seven countries, 10.3 GW. They go in as Status 1, existing: EPM fixes the
capacity from StYr at no cost (main.gms, the existing block), so each unit carries
GEM's start year, GEM's capacity and Capex 0, and everything else, Life, FOM, VOM,
comes from the zone's generic candidate of the same pair, whose FOM is the one the
inherited solar and wind rows already carry. Availability is 1 in every season, the
zone's profile doing the work; pVREProfile has PV and WT for all 16 zones.

THE RULES. The perimeter is the committed step's: the seven countries, Status
'operating', GEM types 'utility-scale solar' and 'wind'; a unit GEM flags as captive,
or the mapping skips as captive, is left out; a unit whose place gem_zones.csv sends
to 'out', Mangystau, Atyrau, West Kazakhstan, is Kazakh West and left out (Aktobe
is in the North zone of the UES and in KAZ_N since v11). The zone is the
first of GEM's city, district and province the table names, else the country's
default row, and the mapping may set it, as it does for two farms GEM leaves
unplaced. The start year is GEM's and must be set by the mapping when GEM gives none.
De-duplication against the inherited table is strict and reported in full. By hand:
the mapping names a GEM unit the table already holds under another name, Nura for
Kabanbai Batyr. By name: a GEM unit whose name tokens, less the generic ones, solar,
wind, farm, power, numerals, zone codes, contain or are contained in those of a
fleet solar or wind row of the same country and technology is a duplicate when the
capacities are within 35 %; the unit's own name is tried before the plant's, so
Quaid-E-Azam 2 - Appolo finds APPOLO rather than QUAID-E-AZAM; a fleet row takes
several GEM units only while their sum stays within the same 35 %; a name match the
capacity rejects is listed, Guzar District's 1.4 MW against the 300 MW GUZAR_PV. By
pool: the table's unnamed aggregates, the three Pakistani wind rows and the SEPS
solar row, are declared pools in the mapping; a pool covers the GEM units of its
country, technology and, if given, zone, oldest first, up to 110 % of its capacity,
and the remainder is added. Units of 50 MW or more keep a name, <PLANT[_UNIT]>_PV_gem
or _WT_gem; smaller ones are pooled per zone, technology and start year as
<ZONE>_PV_gem_<year>, so that 150 Punjab rooftop-scale rows become a dozen.

THE REPORT. Every GEM row with its fate, added, pooled, duplicate, pool-covered, out,
captive or skip, the row it matched or the match the capacity rejected, its zone and
where the zone came from, and GEM's capacity rating, since 28 solar rows are rated
MWp/dc and are taken as given. The tracker is downloaded data: the script runs under
python -I and imports nothing from it.
"""

import argparse
import os
import re
import sys
import unicodedata
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)   # python -I leaves the script's folder off sys.path

from build_committed import (read_csv, write_csv, index, records, number, place_key,  # noqa: E402
                             zone_lookup, retire_year, read_gem, same, COUNTRIES,
                             next_model_year)

COUNTRY_CODE = {"Afghanistan": "AFG", "Kazakhstan": "KAZ", "Kyrgyzstan": "KGZ", "Pakistan": "PAK",
                "Tajikistan": "TAJ", "Turkmenistan": "TUR", "Uzbekistan": "UZB"}
GEM_PAIR = {"utility-scale solar": ("PV", "Solar"), "wind": ("WT", "Wind")}
GEM_COLUMNS = {"id": "GEM unit/phase ID", "country": "Country/area", "plant": "Plant / Project name",
               "unit": "Unit / Phase name", "mw": "Capacity (MW)", "rating": "Capacity rating (solar only)",
               "start": "Start year", "type": "Type", "status": "Status", "city": "City",
               "district": "Major area (prefecture, district)",
               "province": "Subnational unit (state, province)",
               "captive_type": "Captive Industry Type", "captive_industry": "Captive Industry Use",
               "captive_other": "Captive Non Industry Use"}
ACTIONS = ("pool", "duplicate", "skip", "zone", "start_year")

NAMED_FROM = 50.0      # MW: a unit this size keeps its name, smaller ones are pooled by zone, technology and year
POOL_SLACK = 1.10      # an inherited aggregate covers GEM units up to this share of its capacity
MW_TOLERANCE = 0.35    # a name match holds while the capacities differ by less than this share of the larger

GENERIC = {"solar", "pv", "wind", "wt", "farm", "farms", "power", "plant", "park", "energy",
           "station", "project", "phase", "unit", "new", "committed", "cand", "gem", "the", "of",
           "district", "region", "city", "tehsil", "tumani", "oblysy", "ltd", "llp", "ses", "ves",
           "pak", "kaz", "kgz", "taj", "tur", "uzb", "neps", "afg", "herat", "kar", "tkm",
           "pakistan", "kazakhstan", "kyrgyzstan", "tajikistan", "turkmenistan", "uzbekistan",
           "afghanistan"}
ROMAN = re.compile(r"^[ivxl]+$")
GENERIC_ROW = re.compile(r"^[A-Z_]+_(PV_Solar|WT_Wind)_cand(_\d{4})?$")
GEM_ROW = re.compile(r"_(PV|WT)_gem(_\d{4})?$")
DROP_PHRASE = re.compile(r"\b(solar|wind)\s+(farm|project|park|power\s+plant|power\s+station)\b",
                         re.IGNORECASE)

REPORT = ["gem_id", "country", "plant", "unit", "gem_mw", "rating", "gem_start", "tech", "fuel",
          "fate", "g", "z", "zone_from", "start_year", "capacity", "match", "reason"]


def ascii_fold(text):
    """Burnoye, Ongtüstik, Мақтаарал: Latin letters kept, accents dropped, the rest gone."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def tokens(text):
    """The words of a name that say which plant it is: lower-case, ASCII, without the
    generic words, numerals and zone codes. Empty for an aggregate like PAK_S_WT_2031."""
    words = re.split(r"[^a-z0-9]+", ascii_fold(text).lower())
    return {w for w in words if len(w) > 1 and w not in GENERIC and not w.isdigit()
            and not ROMAN.match(w)}


def unit_name(plant, unit, tech, taken):
    """<PLANT[_UNIT]>_<PV|WT>_gem, upper-case ASCII, the words solar farm and wind farm
    dropped, unique among the names taken."""
    base = DROP_PHRASE.sub(" ", ascii_fold(plant))
    if unit and unit != "--":
        base += " " + ascii_fold(unit)
    base = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_").upper() or "UNNAMED"
    name = "%s_%s_gem" % (base, tech)
    n = 2
    while name in taken:
        name = "%s_%d_%s_gem" % (base, n, tech)
        n += 1
    return name


def year_of(text, what):
    try:
        return int(float(text))
    except ValueError:
        raise ValueError("%s: %r is not a year" % (what, text))


def close(a, b):
    """Two capacities within MW_TOLERANCE of the larger."""
    return abs(a - b) <= MW_TOLERANCE * max(a, b)


def name_match(u, fleet_named, assigned, fleet_mw):
    """The fleet row the GEM unit duplicates by name and capacity, or None, with the
    note to report: nothing, or the match the capacity rejected."""
    full = tokens(u["plant"] + " " + u["unit"])
    own = tokens(u["unit"])
    if not full:
        return None, ""
    rows = [r for r in fleet_named if r["country"] == u["country_code"] and r["tech"] == u["tech"]]
    found = [r for r in rows if r["tokens"] and (r["tokens"] <= full or full <= r["tokens"])]
    if not found:
        return None, ""
    if own:
        first = [r for r in found if r["tokens"] & own]
        found = first or found
    found.sort(key=lambda r: -len(r["tokens"] & full) / len(r["tokens"] | full))
    rejected = []
    for r in found:
        g = r["g"]
        taken = sum(mw for _, mw in assigned.get(g, []))
        if not close(u["mw"], fleet_mw[g]):
            rejected.append("%s %s MW" % (g, number(str(fleet_mw[g]))))
        elif taken and not close(u["mw"] + taken, fleet_mw[g]):
            rejected.append("%s already matched by %s" % (g, ", ".join(i for i, _ in assigned[g])))
        else:
            return g, ""
    return None, "name match %s rejected on capacity" % "; ".join(rejected)


def read_specs(path, by_g, col, fleet_mw):
    """The hand decisions: the pools as a list, the rows with a GEM id by id."""
    pools, by_id = [], {}
    for s in records(path):
        action = s["action"].strip()
        if action not in ACTIONS:
            raise ValueError("%s: action must be one of %s, not %r"
                             % (s["gem_id"] or s["g"], ", ".join(ACTIONS), action))
        if s["country"].strip() not in COUNTRIES:
            raise ValueError("%s: %s is not one of the seven countries" % (s["gem_id"], s["country"]))
        if action == "pool":
            g = s["g"].strip()
            if g not in by_g:
                raise KeyError("pool %s is not in the fleet" % g)
            if by_g[g][col["tech"]] != s["tech"].strip():
                raise ValueError("pool %s is %s in the fleet, %s in the mapping"
                                 % (g, by_g[g][col["tech"]], s["tech"]))
            pools.append({"g": g, "country": COUNTRY_CODE[s["country"].strip()], "tech": s["tech"].strip(),
                          "zone": s["z"].strip(), "mw": fleet_mw[g], "covered": []})
            continue
        if not s["gem_id"].strip():
            raise ValueError("a %s row needs a gem_id" % action)
        if s["gem_id"] in by_id:
            raise ValueError("%s appears twice in operating_vre.csv" % s["gem_id"])
        by_id[s["gem_id"]] = s
    return pools, by_id


def read_units(path, by_id, techfuel):
    """GEM's operating solar and wind in the seven countries, checked against the
    mapping's capacities and years, oldest first within country and technology."""
    units = []
    for r in read_gem(path, GEM_COLUMNS):
        if r["country"] not in COUNTRIES or r["status"].lower() != "operating":
            continue
        if r["type"].lower() not in GEM_PAIR:
            continue
        tech, fuel = GEM_PAIR[r["type"].lower()]
        if (tech, fuel) not in techfuel:
            raise KeyError("%s/%s is not a pair of pTechFuel" % (tech, fuel))
        r.update(tech=tech, fuel=fuel, mw=float(r["mw"]), country_code=COUNTRY_CODE[r["country"]],
                 captive=bool(r["captive_type"] or r["captive_industry"] or r["captive_other"]))
        units.append(r)
    missing = sorted(set(by_id) - {u["id"] for u in units})
    if missing:
        raise KeyError("%d rows of operating_vre.csv are not operating solar or wind in this release: %s"
                       % (len(missing), ", ".join(missing)))
    for u in units:
        s = by_id.get(u["id"])
        if s and not (same(s["gem_mw"], str(u["mw"])) and same(s["gem_start"], u["start"])):
            raise ValueError("%s: the mapping says %s MW %s, GEM %s MW %s"
                             % (u["id"], s["gem_mw"], s["gem_start"] or "none", number(str(u["mw"])),
                                u["start"] or "none"))
    units.sort(key=lambda u: (u["country"], u["tech"], year_of(u["start"], u["id"]) if u["start"] else 9999,
                              -u["mw"], u["id"]))
    return units


def main():
    sys.stdout.reconfigure(errors="replace")   # plant names in Cyrillic on a cp1252 console
    ap = argparse.ArgumentParser(description="Add the operating solar and wind farms the fleet lacks.")
    ap.add_argument("--target", default=os.path.join("epm", "input", "data_casa"))
    ap.add_argument("--gem", required=True,
                    help="the GEM Global Integrated Power Tracker, xlsx or csv; run under python -I")
    args = ap.parse_args()

    maps = os.path.join(HERE, "mappings")
    extracted = os.path.join(HERE, "extracted")
    target = os.path.join(REPO, args.target)

    zones = {}
    for r in records(os.path.join(maps, "gem_zones.csv")):
        key = r["place"].strip() if r["place"].strip() == "*" else place_key(r["place"])
        zones.setdefault(r["country"], {})[key] = r["zone"]
    years = {int(r[0]) for r in read_csv(os.path.join(target, "y.csv"))[1] if r[0].strip()}
    model_zones = dict(read_csv(os.path.join(target, "zcmap.csv"))[1])
    techfuel = {(r[0], r[1]) for r in read_csv(os.path.join(target, "pTechFuel.csv"))[1]}

    fleet_path = os.path.join(extracted, "pGenDataInput.csv")
    header, fleet = read_csv(fleet_path)
    col = index(header)
    avail_path = os.path.join(extracted, "pAvailabilityCustom.csv")
    aheader, avail = read_csv(avail_path)
    traj_path = os.path.join(extracted, "pCapexTrajectoriesDefault.csv")
    theader, traj = read_csv(traj_path)

    # Idempotence: what this script added last time goes before it is added again.
    fleet = [r for r in fleet if not GEM_ROW.search(r[col["g"]])]
    avail = [r for r in avail if not GEM_ROW.search(r[0])]
    by_g = {r[col["g"]]: r for r in fleet}
    triples = {(r[0], r[1], r[2]) for r in traj}
    fleet_mw = {g: float(r[col["Capacity"]] or 0) for g, r in by_g.items()}

    pools, by_id = read_specs(os.path.join(maps, "operating_vre.csv"), by_g, col, fleet_mw)
    units = read_units(args.gem, by_id, techfuel)

    # The fleet rows a GEM unit can duplicate: named solar and wind, not the generic candidates.
    fleet_named = []
    for g, r in by_g.items():
        if r[col["tech"]] not in ("PV", "WT") or GENERIC_ROW.match(g):
            continue
        fleet_named.append({"g": g, "tech": r[col["tech"]], "country": model_zones[r[col["z"]]],
                            "tokens": tokens(g)})

    # Fate, pass one: skip, captive, zone, start year, duplicates by hand and by name.
    assigned = {}
    for u in units:
        s = by_id.get(u["id"])
        action = s["action"].strip() if s else ""
        u.update(fate="", g="", match="", reason=s["reason"] if s else "", z="", zone_from="",
                 year=None, capacity="")
        if action == "skip":
            u["fate"] = "skip"
        elif u["captive"]:
            u["fate"], u["reason"] = "captive", "GEM flags the unit as captive"
        if action == "zone":
            u["z"], u["zone_from"] = s["z"].strip(), "mapping"
        else:
            u["z"], u["zone_from"] = zone_lookup(zones, u["country"], u["city"], u["district"], u["province"])
        if u["z"] == "out":
            u["fate"] = u["fate"] or "out"
            u["reason"] = u["reason"] or "Kazakh West, outside the model"
        elif u["z"] not in model_zones:
            raise KeyError("%s: zone %s is not in zcmap.csv" % (u["id"], u["z"]))
        if action == "start_year":
            u["year"] = year_of(s["start_year"], u["id"])
        elif u["start"]:
            u["year"] = year_of(u["start"], u["id"])
        elif not u["fate"]:
            raise ValueError("%s %s %s: GEM gives no start year; set start_year in operating_vre.csv"
                             % (u["id"], u["plant"], u["unit"]))
        if u["fate"]:
            continue
        if action == "duplicate":
            g = s["g"].strip()
            if g not in by_g:
                raise KeyError("%s: duplicate names %s, which is not in the fleet" % (u["id"], g))
            if by_g[g][col["tech"]] != u["tech"] or model_zones[by_g[g][col["z"]]] != u["country_code"]:
                raise ValueError("%s: %s is not %s in %s" % (u["id"], g, u["tech"], u["country"]))
            u["fate"], u["g"], u["match"] = "duplicate", g, "mapping"
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
            continue
        g, note = name_match(u, fleet_named, assigned, fleet_mw)
        if g:
            u["fate"], u["g"], u["match"] = "duplicate", g, "name"
            u["reason"] = "the table holds it as %s, %s MW" % (g, number(str(fleet_mw[g])))
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
        else:
            u["match"] = note

    # Pass two: the pools take the oldest units of their country, technology and zone.
    for p in pools:
        room = p["mw"] * POOL_SLACK
        for u in units:
            if u["fate"] or u["country_code"] != p["country"] or u["tech"] != p["tech"]:
                continue
            if p["zone"] and u["z"] != p["zone"]:
                continue
            if sum(mw for _, mw in p["covered"]) + u["mw"] > room:
                break
            p["covered"].append((u["id"], u["mw"]))
            u["fate"], u["g"], u["match"] = "pool-covered", p["g"], "pool"
            u["reason"] = "covered by the %s MW of %s" % (number(str(p["mw"])), p["g"])

    # Pass three: the rest is added, named or pooled by zone, technology and year.
    taken_names = set(by_g)
    pooled = OrderedDict()
    for u in units:
        if u["fate"]:
            continue
        if u["mw"] >= NAMED_FROM:
            u["fate"] = "added"
            u["g"] = unit_name(u["plant"], u["unit"], u["tech"], taken_names)
            taken_names.add(u["g"])
        else:
            u["fate"] = "pooled"
            u["g"] = "%s_%s_gem_%d" % (u["z"], u["tech"], u["year"])
            pooled.setdefault(u["g"], []).append(u)

    def add_row(g, zone, tech, fuel, year, capacity):
        template = by_g.get("%s_%s_%s_cand" % (zone, tech, fuel))
        if template is None:
            raise KeyError("%s: no %s_%s_%s_cand row to copy life and O&M from" % (g, zone, tech, fuel))
        year = next_model_year(year, years)
        own = {"g": g, "z": zone, "tech": tech, "fuel": fuel, "Status": "1", "StYr": str(year),
               "RetrYr": str(retire_year(year, template[col["Life"]])), "Capacity": capacity,
               "UnitSize": "0", "BuildLimitperYear": capacity, "DescreteCap": "0", "Capex": "0"}
        row = [own[name] if name in own else template[col[name]] for name in header]
        fleet.append(row)
        by_g[g] = row
        avail.append([g] + ["1"] * (len(aheader) - 1))
        if (zone, tech, fuel) not in triples:
            traj.append([zone, tech, fuel] + ["1"] * (len(theader) - 3))
            triples.add((zone, tech, fuel))

    for u in units:
        if u["fate"] == "added":
            u["capacity"] = number(str(u["mw"]))
            u["reason"] = u["reason"] or "operating in GEM, not in the table"
            add_row(u["g"], u["z"], u["tech"], u["fuel"], u["year"], u["capacity"])
    for g, members in pooled.items():
        total = number("%.1f" % sum(u["mw"] for u in members))
        u0 = members[0]
        add_row(g, u0["z"], u0["tech"], u0["fuel"], u0["year"], total)
        for u in members:
            u["capacity"] = total
            u["reason"] = "%d units under %s MW of %d in %s, pooled" % (len(members), number(str(NAMED_FROM)),
                                                                      u0["year"], u0["z"])

    report = [[u["id"], u["country"], u["plant"], u["unit"], number(str(u["mw"])), u["rating"], u["start"],
               u["tech"], u["fuel"], u["fate"], u["g"], u["z"], u["zone_from"],
               str(u["year"]) if u["year"] else "", u["capacity"], u["match"], u["reason"]] for u in units]
    write_csv(fleet_path, header, fleet)
    write_csv(avail_path, aheader, avail)
    write_csv(traj_path, theader, traj)
    write_csv(os.path.join(extracted, "operating_vre_report.csv"), REPORT, report)
    summary(units, fleet, col, avail, traj, pools, pooled, fleet_mw)


def summary(units, fleet, col, avail, traj, pools, pooled, fleet_mw):
    """What was done, on the console: counts, a table by country and technology, every
    duplicate, every name match the capacity rejected, every pool."""
    added = [u for u in units if u["fate"] in ("added", "pooled")]
    print("GEM operating solar and wind, seven countries  %d units %8.1f MW"
          % (len(units), sum(u["mw"] for u in units)))
    print("fleet units          %d" % len(fleet))
    print("existing (Status 1)  %d" % sum(1 for r in fleet if r[col["Status"]] == "1"))
    print("rows added           %d named, %d pooled from %d units, %.1f MW in all"
          % (sum(1 for u in units if u["fate"] == "added"), len(pooled),
             sum(len(m) for m in pooled.values()), sum(u["mw"] for u in added)))
    print("availability rows    %d" % len(avail))
    print("trajectory rows      %d" % len(traj))
    dc = [u for u in added if u["rating"].lower().startswith("mwp")]
    print("rated MWp/dc, taken as given  %d units %8.1f MW" % (len(dc), sum(u["mw"] for u in dc)))
    print("")
    print("country       tech   GEM MW  added MW  duplicate  covered    out  captive/skip")
    for country in sorted({u["country"] for u in units}):
        for tech in ("PV", "WT"):
            us = [u for u in units if u["country"] == country and u["tech"] == tech]
            if not us:
                continue

            def mw(*fates):
                return sum(u["mw"] for u in us if u["fate"] in fates)
            print("%-13s %-4s %8.1f %9.1f %10.1f %8.1f %6.1f %9.1f"
                  % (country, tech, sum(u["mw"] for u in us), mw("added", "pooled"), mw("duplicate"),
                     mw("pool-covered"), mw("out"), mw("captive", "skip")))
    print("")
    print("duplicates, not added:")
    for u in units:
        if u["fate"] == "duplicate":
            print("  %s %s %s, %s MW %s -> %s, %s MW (%s)"
                  % (u["id"], u["plant"], u["unit"] if u["unit"] != "--" else "", number(str(u["mw"])),
                     u["start"], u["g"], number(str(fleet_mw[u["g"]])), u["match"]))
    print("name matches rejected on capacity, added:")
    for u in units:
        if u["match"].startswith("name match"):
            print("  %s %s %s, %s MW: %s" % (u["id"], u["plant"], u["unit"] if u["unit"] != "--" else "",
                                              number(str(u["mw"])), u["match"]))
    print("pools:")
    for p in pools:
        print("  %s %s MW covers %d units, %.1f MW%s"
              % (p["g"], number(str(p["mw"])), len(p["covered"]), sum(mw for _, mw in p["covered"]),
                 ", zone %s" % p["zone"] if p["zone"] else ""))
    print("skipped by hand or captive:")
    for u in units:
        if u["fate"] in ("skip", "captive"):
            print("  %s %s %s, %s MW %s: %s" % (u["id"], u["plant"], u["unit"] if u["unit"] != "--" else "",
                                                 number(str(u["mw"])), u["start"], u["reason"][:90]))


if __name__ == "__main__":
    main()
