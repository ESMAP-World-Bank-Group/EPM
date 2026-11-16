# -*- coding: utf-8 -*-
"""Add the operating thermal, hydro and nuclear units the fleet lacks, fill its zero-MW rows.

Usage, from the repository root, after build_operating_vre.py and before build_trade.py:

    python -I data_build/build_operating_dispatchable.py --gem <the GEM tracker, xlsx or a csv cut of it>

Reads:
  data_build/mappings/operating_dispatchable.csv  the hand decisions: pool, duplicate, commission, fill, table, new, skip
  data_build/mappings/gem_zones.csv               GEM city, district or province -> model zone, one * default per country
  data_build/mappings/thermal_plants.csv          fleet unit -> DeCA plant, for the units added (build_costs.read_decks)
  --books, the DeCA AssumptionBooks, Thermal PP sheets
  data_build/extracted/pGenDataInput.csv          the fleet as build_operating_vre.py left it
  data_build/extracted/pAvailabilityCustom.csv    one row per fleet unit
  data_build/extracted/pCapexTrajectoriesDefault.csv
  <target>/pTechFuel.csv, <target>/y.csv, <target>/zcmap.csv   the model's pairs, years and zones
  --gem, required: the Global Energy Monitor Global Integrated Power Tracker, xlsx or csv

Writes:
  data_build/extracted/pGenDataInput.csv              rewritten with the operating units added, commissioned or filled in
  data_build/extracted/pAvailabilityCustom.csv        one row appended per unit added
  data_build/extracted/pCapexTrajectoriesDefault.csv  a flat row appended per (zone, tech, fuel) the fleet lacked
  data_build/extracted/operating_dispatchable_report.csv  what became of every GEM row, and why

RUN ORDER. Sixth of the fleet chain, after build_operating_vre.py, whose helpers and
rules it shares, and before build_trade.py. Idempotent on its own rows, which carry a
_gem suffix and are dropped before being added again; the candidates it commissions
come back from build_fleet.py when the chain runs in order.

WHAT IT ADDS. The 2020 table is a photograph of that year: the thermal and hydro
plants commissioned since are not in it, 1.5 GW of Uzbek combined cycles of 2020
alone, and against IRENA's end-2024 statistics the exogenous 2026 fleet of the
November v2 build was short by 4.4 GW of thermal in Pakistan, 3.9 in Uzbekistan and
1.2 in Turkmenistan. GEM holds the operating units of every type; those of the seven
countries other than solar and wind, which build_operating_vre.py did, are all read
here. The units started in 2020 or later, or with no start year, are what the table
can lack, and go in as Status 1 when nothing matches them, as the solar and wind did: GEM's start year, GEM's capacity, Capex 0, everything else from
the zone's generic candidate of the same pair, or, for hydro, from the zone's
median-priced hydro candidate as build_committed.py does. The pair follows
build_committed.py's gem_pair: coal to ST, or CHP when GEM flags heat, Coal_KAZ_S in
KAZ_S; oil and gas by technology to CCGT, GT, ST or ICE, and to LNG where GEM classes
the fuel so and the model has the pair, the Pakistani RLNG plants; hydropower to
HY/Water; nuclear to ST/UR. ICE/Gas is not a pair of pTechFuel and is carried as
GT/Gas, as Bishkekselmash is among the committed units. Availability: a thermal unit
copies the row of the candidate it copies its costs from, a new machine; a hydro unit
takes the capacity-weighted seasons of the zone's existing hydro, the country's when
the zone has none.

DeCA COSTS. Since v11e (November 2026) a unit added whose name thermal_plants.csv
matches to a DeCA plant takes that plant's heat rate, VOM and derating, as the units
of the 2020 table do in build_costs.py and through the same function, deca_cost: the
heat rate from the plant's efficiency, DeCA's VOM where it departs from its default
and the template's otherwise, a Kazakh gas plant's own transport on top, and the
plant's flat derating as availability. Until then the sixth block of Astana-2, 120 MW
of coal of 2021, and Topar 3R ran on the 9.75 heat rate of the candidate they copy,
where DeCA gives Astana-2 16.40. The 57 MW Aktobe unit of 2023 is left out of the
mapping: a Siemens SGT-800 that took the plant past the 118 MW DeCA carries, it keeps
the costs of the combined-cycle candidate it copies. A template whose VOM carries a
Kazakh gas plant's own transport is refused: the unit would pay another plant's
pipeline.

THE RULES. The perimeter is the committed step's: the seven countries, Status
'operating'; a captive unit is left out unless the mapping decides it, Topar 3R
replacing a unit of a plant the table carries, as is a unit whose place gem_zones.csv
sends to 'out', Kazakh West (Aktobe region has been in KAZ_N since v11). A GEM type with
no pair in pTechFuel, bioenergy, is skipped and listed. The zone is the first of GEM's city, district and
province the table names, else the country's default, and the mapping may set it, as
it does for the Karachi plants GEM places in Sindh. De-duplication against the
inherited table is strict and reported in full. By name: a unit whose name tokens,
less the generic ones, contain or are contained in those of a fleet row of the same
country and family, thermal, hydro or nuclear, the table's technology labels being
loose, is a duplicate of a Status 1 row when the capacities are within 35 %, and
commissions a Status 2 or 3 row of that size: the table planned it, it is now
running, so the row turns to Status 1 with GEM's year and capacity and no capex rather
than staying a candidate the model could build again, Karot. By hand: the mapping
names the row a unit duplicates where the names differ or the table's aggregate
carries more than the unit, Navoi CC2 inside NAVOI_CCGT_2031, K-2 and K-3 inside the
3,300 MW Karachi coastal row, Thar Energy inside the 1,533 MW Thar Block-II Hub row;
names the candidate a unit commissions where the spelling differs, Suki Kinari, or
where two units commission one row, Thar Block I; and declares a unit new where the
name match would have merged two plants, ACWA's Sirdarya I with the committed Sirdarya
II, the 2021 Lebap turbines with the 2014 ones, the Takhiatash combined cycles with a
steam row. The mapping's tech, fuel, z and start_year columns override GEM's whatever
the action. By pool: an unnamed aggregate of the table, PAK_N_HY_NEW_2031, covers the
small units of its country, technology and zone, oldest first, up to 110 % of its
capacity. Units of 50 MW and more keep a name, <PLANT[_UNIT]>_<TECH>_gem; smaller
ones are pooled per zone, technology and start year as <ZONE>_<TECH>_gem_<year>.

THE OLDER UNITS. A unit started before 2020 is in the table already, under its own
name or inside an aggregate, and is never added unless the mapping declares it new:
Turakurgan unit 1, China Power Hub's two coal units at Hub and Mary-3, the 1,574 MW
combined cycle of 2018 the name match had read as part of the older Mary rows. Every
other one is matched only, after the units of the window so that their
matches do not move: a duplicate of a Status 1 row of its country and family whose
capacity is within 35 % of the unit or of its whole plant, Dushanbe-2's four units
inside the 400 MW of DUSHANBE-2_CHP_2031; else, where the table holds a row of its
name at 0 MW with a start year within 4 of its own, it fills the row: GEM's capacity
and start year go in, the row's retirement, costs and availability stay, Capex 0. The
table held Haveli Bahadur Shah, Bhikki, Nandipur and Guddu's 747 MW combined cycle,
3.7 GW running since 2014 to 2018, at 0 MW, and the mapping names the row each fills,
with the fuel where the table's is stale, Nandipur on RLNG. A unit matching neither
is 'table', assumed inside it under another name, and the IRENA check noted in
build_casa.yaml bounds the error, by country only: Mary-3 hid behind a phantom Abadan
row until a plant-by-plant tally against GEM found it. The mapping may skip a unit GEM
still lists as operating, the Hub, Lalpir and Pakgen oil plants whose contracts ended
in 2024.

THE REPORT. Every GEM row with its fate, added, pooled, commissioned, filled,
duplicate, table, pool-covered, out, captive or skip, the row it matched or the match the capacity
rejected, its pair and where the pair came from, its zone and where the zone came
from. The tracker is downloaded data: the script runs under python -I and imports
nothing from it.
"""

import argparse
import os
import re
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)   # python -I leaves the script's folder off sys.path

from build_committed import (read_csv, write_csv, index, records, number, place_key,  # noqa: E402
                             zone_lookup, retire_year, read_gem, same, gem_pair, cost_source,
                             COUNTRIES, next_model_year)
from build_operating_vre import (COUNTRY_CODE, GEM_COLUMNS as VRE_COLUMNS, GEM_PAIR as VRE_TYPES,  # noqa: E402
                                 NAMED_FROM, POOL_SLACK, MW_TOLERANCE, GENERIC as VRE_GENERIC, ROMAN,
                                 ascii_fold, year_of, close)
from build_costs import read_decks, deca_plant, carries_transport, deca_cost  # noqa: E402

ADD_FROM = 2020        # the 2020 table holds what ran before: GEM units started this year or later, or undated,
                       # are added when nothing matches them; older ones fill or duplicate a row, or are 'table'
FILL_YEARS = 4         # a zero-MW row is filled by an older unit started within this many years of the row's StYr
ACTIONS = ("pool", "duplicate", "commission", "fill", "table", "new", "skip")
GEM_COLUMNS = dict(VRE_COLUMNS, technology="Technology",
                   fuel_class="Fuel classification (oil/gas only)", chp="CHP")
NEAREST = {("ICE", "Gas"): ("GT", "Gas")}    # pairs pTechFuel lacks, and what stands in for them
OUTSIDE = {"Solar", "Wind", "Battery", "Import"}   # fleet fuels no unit read here can match

GENERIC = VRE_GENERIC | {
    "thermal", "tpp", "tps", "hps", "gres", "tets", "chp", "cogeneration", "combined", "cycle", "ccgt",
    "gt", "st", "ice", "hy", "hpp", "npp", "nuclear", "hydro", "hydroelectric", "hydropower", "steam",
    "turbine", "turbines", "gas", "coal", "oil", "diesel", "hfo", "lng", "rlng", "ur", "water", "complex",
    "extension", "expansion", "block", "stage", "limited", "company", "co", "generation", "genco",
    "ipp", "pvt", "private", "electric", "electricity", "power", "plant", "unit", "units"}
UNIT_WORD = re.compile(r"^(cc|st|gt|u|unit|block|phase)?\d+[a-z]?$")   # CC2, ST12, 3R, 1
GENERIC_ROW = re.compile(r"_cand(_\d{4})?$")
GEM_ROW = re.compile(r"_(ST|CCGT|GT|ICE|CHP|HY)_gem(_\d{4})?$")
DROP_WORD = re.compile(r"\b(power|station|plant|thermal|hydroelectric|hydropower|combined|cycle|nuclear|unit)\b",
                       re.IGNORECASE)

REPORT = ["gem_id", "country", "plant", "unit", "gem_mw", "gem_type", "gem_technology", "gem_start",
          "tech", "fuel", "pair_from", "fate", "g", "z", "zone_from", "start_year", "capacity", "match",
          "reason"]


def family(fuel):
    """Thermal, hydro or nuclear: the table's technology labels are too loose to match on."""
    if fuel == "Water":
        return "hydro"
    if fuel == "UR":
        return "nuclear"
    if fuel in OUTSIDE:
        return ""
    return "thermal"


def tokens(text):
    """The words of a name that say which plant it is: lower-case, ASCII, without the
    generic words, numerals, unit numbers and zone codes."""
    words = re.split(r"[^a-z0-9]+", ascii_fold(text).lower())
    return {w for w in words if len(w) > 1 and w not in GENERIC and not w.isdigit()
            and not ROMAN.match(w) and not UNIT_WORD.match(w)}


def unit_name(plant, unit, tech, taken):
    """<PLANT[_UNIT]>_<TECH>_gem, upper-case ASCII, the words power station and the
    like dropped, unique among the names taken."""
    base = DROP_WORD.sub(" ", ascii_fold(plant))
    if unit and unit != "--":
        base += " " + DROP_WORD.sub(" ", ascii_fold(unit))
    base = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_").upper() or "UNNAMED"
    name = "%s_%s_gem" % (base, tech)
    n = 2
    while name in taken:
        name = "%s_%d_%s_gem" % (base, n, tech)
        n += 1
    return name


def rows_by_name(u, fleet_named):
    """The fleet rows of the unit's country and family whose name tokens contain or are
    contained in the unit's, best overlap first, those sharing a token with the unit's
    own name before the others."""
    full = tokens(u["plant"] + " " + u["unit"])
    own = tokens(u["unit"])
    if not full:
        return []
    rows = [r for r in fleet_named if r["country"] == u["country_code"] and r["family"] == family(u["fuel"])]
    found = [r for r in rows if r["tokens"] and (r["tokens"] <= full or full <= r["tokens"])]
    if own:
        first = [r for r in found if r["tokens"] & own]
        found = first or found
    found.sort(key=lambda r: -len(r["tokens"] & full) / len(r["tokens"] | full))
    return found


def name_match(u, fleet_named, assigned, fleet_mw):
    """The fleet row the GEM unit duplicates or commissions by name and capacity, or
    None, with the note to report: nothing, or the match the capacity rejected."""
    found = rows_by_name(u, fleet_named)
    if not found:
        return None, ""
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


def old_match(u, fleet_named, assigned, fleet_mw, plant_mw):
    """What a unit started before ADD_FROM is in the table as: fate, row, note. It
    duplicates a Status 1 row of its name within MW_TOLERANCE of the unit or of its
    whole plant; it fills a Status 1 row of its name at 0 MW started within FILL_YEARS
    of it, the nearest year first; else it is 'table', inside the table under another
    name or aggregate, with the rows its name met and the capacity or status rejected."""
    rejected = []
    for r in rows_by_name(u, fleet_named):
        g = r["g"]
        if r["status"] != "1":
            rejected.append("%s Status %s" % (g, r["status"]))
            continue
        if fleet_mw[g] <= 0:
            continue
        taken = sum(mw for _, mw in assigned.get(g, []))
        if close(u["mw"], fleet_mw[g]) and (not taken or close(u["mw"] + taken, fleet_mw[g])):
            return "duplicate", g, ""
        if (close(plant_mw[(u["country"], u["plant"])], fleet_mw[g])
                and taken + u["mw"] <= fleet_mw[g] * (1 + MW_TOLERANCE)):
            return "duplicate", g, ""
        rejected.append("%s %s MW" % (g, number(str(fleet_mw[g]))))
    empty = [r for r in rows_by_name(u, fleet_named) if r["status"] == "1" and fleet_mw[r["g"]] <= 0
             and r["year"] is not None]
    near = sorted((r for r in empty if abs(r["year"] - u["year"]) <= FILL_YEARS),
                  key=lambda r: abs(r["year"] - u["year"]))
    if near:
        return "filled", near[0]["g"], ""
    rejected.extend("%s 0 MW from %d" % (r["g"], r["year"]) for r in empty)
    return "table", "", "name match %s rejected" % "; ".join(rejected) if rejected else ""


def read_specs(path, by_g, col, fleet_mw):
    """The hand decisions: the pools as a list, the rows with a GEM id by id."""
    pools, by_id = [], {}
    for s in records(path):
        action = s["action"].strip()
        if action and action not in ACTIONS:
            raise ValueError("%s: action must be one of %s or empty, not %r"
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
            raise ValueError("a row with action %r needs a gem_id" % action)
        if s["gem_id"] in by_id:
            raise ValueError("%s appears twice in operating_dispatchable.csv" % s["gem_id"])
        if action in ("duplicate", "commission", "fill") and not s["g"].strip():
            raise ValueError("%s: a %s row names the fleet row in g" % (s["gem_id"], action))
        if bool(s["tech"].strip()) != bool(s["fuel"].strip()):
            raise ValueError("%s: tech and fuel are overridden together or not at all" % s["gem_id"])
        by_id[s["gem_id"]] = s
    return pools, by_id


def read_units(path, by_id):
    """GEM's operating units other than solar and wind in the seven countries, of any
    start year, checked against the mapping's capacities and years, oldest first
    within country and family."""
    units = []
    for r in read_gem(path, GEM_COLUMNS):
        if r["country"] not in COUNTRIES or r["status"].lower() != "operating":
            continue
        if r["type"].lower() in VRE_TYPES:
            continue
        r.update(mw=float(r["mw"]), country_code=COUNTRY_CODE[r["country"]],
                 captive=bool(r["captive_type"] or r["captive_industry"] or r["captive_other"]))
        units.append(r)
    missing = sorted(set(by_id) - {u["id"] for u in units})
    if missing:
        raise KeyError("%d rows of operating_dispatchable.csv are not operating thermal, hydro or nuclear "
                       "units in this release: %s" % (len(missing), ", ".join(missing)))
    for u in units:
        s = by_id.get(u["id"])
        if s and not (same(s["gem_mw"], str(u["mw"])) and same(s["gem_start"], u["start"])):
            raise ValueError("%s: the mapping says %s MW %s, GEM %s MW %s"
                             % (u["id"], s["gem_mw"], s["gem_start"] or "none", number(str(u["mw"])),
                                u["start"] or "none"))
    units.sort(key=lambda u: (u["country"], u["type"], year_of(u["start"], u["id"]) if u["start"].strip() else 9999,
                              -u["mw"], u["id"]))
    return units


def pair_of(u, s, techfuel):
    """The model's (tech, fuel) for the unit and where it came from; no tech when GEM's
    type has no pair in the model, with the reason to report."""
    if s and s["tech"].strip():
        tech, fuel = s["tech"].strip(), s["fuel"].strip()
        if (tech, fuel) not in techfuel:
            raise KeyError("%s: %s/%s from the mapping is not a pair of pTechFuel" % (u["id"], tech, fuel))
        return tech, fuel, "mapping"
    try:
        tech, fuel = gem_pair(u["type"], u["technology"], u["chp"], u["z"])
    except ValueError as e:
        return "", "", str(e)
    source = "gem_pair"
    if fuel == "Gas" and u["fuel_class"].strip().lower().startswith("lng") and (tech, "LNG") in techfuel:
        fuel, source = "LNG", "gem_pair, LNG"
    if (tech, fuel) not in techfuel:
        if (tech, fuel) not in NEAREST:
            raise KeyError("%s: %s/%s is not a pair of pTechFuel and nothing stands in for it"
                           % (u["id"], tech, fuel))
        near = NEAREST[(tech, fuel)]
        source = "%s/%s is not a pair of pTechFuel, carried as %s/%s" % (tech, fuel, near[0], near[1])
        tech, fuel = near
    return tech, fuel, source


def main():
    sys.stdout.reconfigure(errors="replace")   # plant names in Cyrillic on a cp1252 console
    ap = argparse.ArgumentParser(description="Add the operating thermal, hydro and nuclear units the fleet lacks.")
    ap.add_argument("--target", default=os.path.join("epm", "input", "data_casa"))
    ap.add_argument("--gem", required=True,
                    help="the GEM Global Integrated Power Tracker, xlsx or csv; run under python -I")
    ap.add_argument("--books", default=os.path.join("..", "data_collection", "Mercados"),
                    help="the DeCA AssumptionBooks, relative to the repository root, as for build_costs.py")
    args = ap.parse_args()

    maps = os.path.join(HERE, "mappings")
    extracted = os.path.join(HERE, "extracted")
    target = os.path.join(REPO, args.target)
    thermal_map, decks = read_decks(maps, args.books)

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
    avail_by_g = {r[0]: r for r in avail}
    triples = {(r[0], r[1], r[2]) for r in traj}
    fleet_mw = {g: float(r[col["Capacity"]] or 0) for g, r in by_g.items()}

    pools, by_id = read_specs(os.path.join(maps, "operating_dispatchable.csv"), by_g, col, fleet_mw)
    units = read_units(args.gem, by_id)
    plant_mw = {}
    for u in units:
        plant_mw[(u["country"], u["plant"])] = plant_mw.get((u["country"], u["plant"]), 0.0) + u["mw"]

    # The fleet rows a GEM unit can duplicate, commission or fill: named thermal, hydro
    # and nuclear rows of any status, not the generic candidates.
    fleet_named = []
    for g, r in by_g.items():
        fam = family(r[col["fuel"]])
        if not fam or GENERIC_ROW.search(g):
            continue
        fleet_named.append({"g": g, "family": fam, "country": model_zones[r[col["z"]]], "tokens": tokens(g),
                            "status": r[col["Status"]].strip(),
                            "year": int(r[col["StYr"]]) if r[col["StYr"]].strip() else None})

    def check_row(u, g, action, statuses):
        if g not in by_g:
            raise KeyError("%s: %s names %s, which is not in the fleet" % (u["id"], action, g))
        row = by_g[g]
        if family(row[col["fuel"]]) != family(u["fuel"]) or model_zones[row[col["z"]]] != u["country_code"]:
            raise ValueError("%s: %s is not %s in %s" % (u["id"], g, family(u["fuel"]), u["country"]))
        status = row[col["Status"]].strip()
        if action == "fill":
            if status != "1":
                raise ValueError("%s: %s is Status %s, fill needs a Status 1 row" % (u["id"], g, status))
            return
        if action == "commission" and status == "1":
            # The chain is rerun on its own output: a row this script commissioned last
            # time is Status 1 at no capex from the unit's year, and goes through again.
            if row[col["Capex"]].strip() != "0" or int(row[col["StYr"]]) > u["year"]:
                raise ValueError("%s: %s is already Status 1, %s MW from %s, not a candidate to commission"
                                 % (u["id"], g, row[col["Capacity"]], row[col["StYr"]]))
        elif status not in statuses:
            raise ValueError("%s: %s is Status %s, %s needs Status %s"
                             % (u["id"], g, status, action, " or ".join(statuses)))

    # Fate, pass one: skip, captive, out, no pair, duplicates, commissions and fills by
    # hand and by name; the units started before ADD_FROM wait for the window's matches.
    assigned = {}
    commissions = OrderedDict()
    fills = OrderedDict()
    older = []
    for u in units:
        s = by_id.get(u["id"])
        action = s["action"].strip() if s else ""
        u.update(fate="", g="", match="", reason=s["reason"] if s else "", z="", zone_from="",
                 year=None, capacity="", tech="", fuel="", pair_from="")
        if action == "skip":
            u["fate"] = "skip"
        elif u["captive"] and not action:
            u["fate"], u["reason"] = "captive", "GEM flags the unit as captive"
        if s and s["z"].strip():
            u["z"], u["zone_from"] = s["z"].strip(), "mapping"
        else:
            u["z"], u["zone_from"] = zone_lookup(zones, u["country"], u["city"], u["district"], u["province"])
        if u["z"] == "out":
            u["fate"] = u["fate"] or "out"
            u["reason"] = u["reason"] or "Kazakh West, outside the model"
        elif u["z"] not in model_zones:
            raise KeyError("%s: zone %s is not in zcmap.csv" % (u["id"], u["z"]))
        u["tech"], u["fuel"], u["pair_from"] = pair_of(u, s, techfuel)
        if not u["tech"]:
            u["fate"] = u["fate"] or "skip"
            u["reason"] = u["reason"] or u["pair_from"]
            u["pair_from"] = ""
        if s and s["start_year"].strip():
            u["year"] = year_of(s["start_year"], u["id"])
        elif u["start"].strip():
            u["year"] = year_of(u["start"], u["id"])
        elif not u["fate"]:
            raise ValueError("%s %s %s: GEM gives no start year; set start_year or skip it in "
                             "operating_dispatchable.csv" % (u["id"], u["plant"], u["unit"]))
        if u["fate"]:
            continue
        if action == "duplicate":
            g = s["g"].strip()
            check_row(u, g, action, ("1", "2"))
            u["fate"], u["g"], u["match"] = "duplicate", g, "mapping"
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
            continue
        if action == "commission":
            g = s["g"].strip()
            check_row(u, g, action, ("2", "3"))
            u["fate"], u["g"], u["match"] = "commissioned", g, "mapping"
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
            commissions.setdefault(g, []).append(u)
            continue
        if action == "fill":
            g = s["g"].strip()
            check_row(u, g, action, ("1",))
            u["fate"], u["g"], u["match"] = "filled", g, "mapping"
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
            fills.setdefault(g, []).append(u)
            continue
        if action == "table":
            u["fate"] = "table"
            u["reason"] = u["reason"] or "inside the table under another name, by the mapping"
            continue
        if action == "new":
            u["reason"] = u["reason"] or "declared new in the mapping"
            continue
        if u["year"] < ADD_FROM:
            older.append(u)
            continue
        g, note = name_match(u, fleet_named, assigned, fleet_mw)
        if g and by_g[g][col["Status"]].strip() == "1":
            u["fate"], u["g"], u["match"] = "duplicate", g, "name"
            u["reason"] = "the table holds it as %s, %s MW" % (g, number(str(fleet_mw[g])))
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
        elif g:
            u["fate"], u["g"], u["match"] = "commissioned", g, "name"
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
            commissions.setdefault(g, []).append(u)
        else:
            u["match"] = note

    # Pass one, the older units: in the table already, by name or inside an aggregate,
    # unless the table holds a row of their name at 0 MW; never added.
    for u in older:
        fate, g, note = old_match(u, fleet_named, assigned, fleet_mw, plant_mw)
        u["fate"], u["g"], u["match"] = fate, g, note or ("name" if g else "")
        if fate == "duplicate":
            u["reason"] = "the table holds it as %s, %s MW" % (g, number(str(fleet_mw[g])))
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
        elif fate == "filled":
            assigned.setdefault(g, []).append((u["id"], u["mw"]))
            fills.setdefault(g, []).append(u)
        else:
            u["reason"] = "started before %d: inside the table under another name or aggregate" % ADD_FROM

    # Pass two: the pools take the oldest units of the window of their country, technology and zone.
    for p in pools:
        room = p["mw"] * POOL_SLACK
        for u in units:
            if u["fate"] or u["year"] < ADD_FROM or u["country_code"] != p["country"] or u["tech"] != p["tech"]:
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

    def template_for(g, zone, tech, fuel):
        """The row whose non-own columns a unit copies: the zone's generic candidate of
        the pair, else the zone's median-priced candidate of the pair as the committed
        step does, else, hydro in a zone with no hydro candidate at all, the zone's
        largest existing row of the pair."""
        row = by_g.get("%s_%s_%s_cand" % (zone, tech, fuel))
        if row is not None:
            return row, row[col["g"]]
        try:
            return cost_source(fleet, by_g, "zone_median", zone, tech, fuel, col)
        except KeyError:
            pass
        rows = [r for r in fleet if r[col["z"]] == zone and r[col["Status"]] == "1" and r[col["tech"]] == tech
                and r[col["fuel"]] == fuel and r[col["g"]] in avail_by_g and float(r[col["Capacity"]] or 0) > 0]
        if not rows:
            raise KeyError("%s: no %s_%s_%s_cand row, no Status 3 %s/%s candidate and no existing %s/%s unit "
                           "in %s to copy life and O&M from" % (g, zone, tech, fuel, tech, fuel, tech, fuel, zone))
        row = max(rows, key=lambda r: float(r[col["Capacity"]]))
        return row, "largest:" + row[col["g"]]

    def hydro_seasons(zone, country):
        """The capacity-weighted availability of the zone's existing hydro, the country's
        when the zone has none."""
        for where in (lambda r: r[col["z"]] == zone, lambda r: model_zones[r[col["z"]]] == country):
            rows = [r for r in fleet if r[col["tech"]] == "HY" and r[col["Status"]] == "1" and where(r)
                    and r[col["g"]] in avail_by_g and float(r[col["Capacity"]] or 0) > 0]
            if rows:
                break
        else:
            raise KeyError("no existing hydro with an availability row in %s or %s" % (zone, country))
        total = sum(float(r[col["Capacity"]]) for r in rows)
        seasons = []
        for j in range(1, len(aheader)):
            seasons.append("%.4f" % (sum(float(r[col["Capacity"]]) * float(avail_by_g[r[col["g"]]][j])
                                         for r in rows) / total))
        return seasons

    def add_row(g, zone, tech, fuel, year, capacity, country):
        template, source = template_for(g, zone, tech, fuel)
        held = deca_plant(thermal_map, decks, template[col["g"]])
        if held is not None and carries_transport(held[0], held[2], template[col["fuel"]]):
            raise ValueError("%s: the VOM of %s carries the gas transport of %s %s, which a unit copying it "
                             "would pay as its own" % (g, source, held[0], held[1]))
        year = next_model_year(year, years)
        own = {"g": g, "z": zone, "tech": tech, "fuel": fuel, "Status": "1", "StYr": str(year),
               "RetrYr": str(retire_year(year, template[col["Life"]])), "Capacity": capacity,
               "UnitSize": "0", "BuildLimitperYear": capacity, "DescreteCap": "0", "Capex": "0"}
        row = [own[name] if name in own else template[col[name]] for name in header]
        matched = deca_plant(thermal_map, decks, g)
        if matched is not None:
            cc, plant, stated = matched
            base = float(template[col["VOM"]]) if template[col["VOM"]].strip() else 0.0
            hr, vom, _term, _why = deca_cost(cc, plant, stated, fuel, base, "the VOM of " + source)
            row[col["HeatRate"]] = "{0:.4f}".format(hr)
            row[col["VOM"]] = "{0:.4f}".format(vom)
            if stated[3] is None:
                raise ValueError("%s: DeCA %s %s states no available capacity to derate it by" % (g, cc, plant))
            source += "; heat rate, VOM and availability from DeCA %s %s" % (cc, plant)
        fleet.append(row)
        by_g[g] = row
        if tech == "HY":
            seasons = hydro_seasons(zone, country)
        elif matched is not None:
            # An existing unit takes its plant's derating, as build_hydro.py gives the
            # units of the 2020 table, flat; build_planned.py shapes it for maintenance.
            seasons = ["{0:.6g}".format(matched[2][3])] * (len(aheader) - 1)
        elif template[col["g"]] in avail_by_g:
            seasons = list(avail_by_g[template[col["g"]]][1:])
        else:
            raise KeyError("%s: %s has no availability row to copy" % (g, source))
        avail.append([g] + seasons)
        avail_by_g[g] = avail[-1]
        if (zone, tech, fuel) not in triples:
            traj.append([zone, tech, fuel] + ["1"] * (len(theader) - 3))
            triples.add((zone, tech, fuel))
        return source

    for u in units:
        if u["fate"] == "added":
            u["capacity"] = number(str(u["mw"]))
            source = add_row(u["g"], u["z"], u["tech"], u["fuel"], u["year"], u["capacity"], u["country_code"])
            u["reason"] = u["reason"] or "operating in GEM, not in the table"
            u["match"] = u["match"] or "costs from " + source
    for g, members in pooled.items():
        total = number("%.1f" % sum(u["mw"] for u in members))
        u0 = members[0]
        source = add_row(g, u0["z"], u0["tech"], u0["fuel"], u0["year"], total, u0["country_code"])
        for u in members:
            u["capacity"] = total
            u["reason"] = "%d units under %s MW of %d in %s, pooled" % (len(members), number(str(NAMED_FROM)),
                                                                      u0["year"], u0["z"])
            u["match"] = u["match"] or "costs from " + source

    # The candidates and committed rows that are running: Status 1, GEM's year and
    # capacity, no capex, the row's own costs and availability kept.
    for g, members in commissions.items():
        row = by_g[g]
        year = min(u["year"] for u in members)
        total = number("%.1f" % sum(u["mw"] for u in members))
        was = "Status %s, %s MW from %s" % (row[col["Status"]], number(str(fleet_mw[g])), row[col["StYr"]])
        row[col["Status"]] = "1"
        row[col["StYr"]] = str(year)
        row[col["RetrYr"]] = str(retire_year(year, row[col["Life"]]))
        row[col["Capacity"]] = total
        row[col["BuildLimitperYear"]] = total
        row[col["UnitSize"]] = "0"
        row[col["DescreteCap"]] = "0"
        row[col["Capex"]] = "0"
        for u in members:
            u["capacity"] = total
            u["reason"] = u["reason"] or "the table planned it as %s, %s; running since %d" % (g, was, year)

    # The rows the table holds at 0 MW that are running: GEM's year and capacity, the
    # row's own retirement, costs and availability kept, the mapping's pair when given.
    # On a rerun the row already holds the units' total and goes through again.
    for g, members in fills.items():
        row = by_g[g]
        year = min(u["year"] for u in members)
        total = number("%.1f" % sum(u["mw"] for u in members))
        held = float(row[col["Capacity"]] or 0)
        if held and abs(held - float(total)) > 0.05:
            raise ValueError("%s holds %s MW, not 0: %s cannot fill it"
                             % (g, row[col["Capacity"]], ", ".join(u["id"] for u in members)))
        was = "%s/%s, 0 MW from %s" % (row[col["tech"]], row[col["fuel"]], row[col["StYr"]])
        row[col["StYr"]] = str(year)
        row[col["Capacity"]] = total
        row[col["BuildLimitperYear"]] = total
        row[col["UnitSize"]] = "0"
        row[col["DescreteCap"]] = "0"
        row[col["Capex"]] = "0"
        if members[0]["pair_from"] == "mapping":
            row[col["tech"]], row[col["fuel"]] = members[0]["tech"], members[0]["fuel"]
        for u in members:
            u["capacity"] = total
            u["reason"] = u["reason"] or "the table held it as %s, %s; running since %d" % (g, was, year)
    both = set(fills) & set(commissions)
    if both:
        raise ValueError("rows both filled and commissioned: %s" % ", ".join(sorted(both)))

    report = [[u["id"], u["country"], u["plant"], u["unit"], number(str(u["mw"])), u["type"], u["technology"],
               u["start"], u["tech"], u["fuel"], u["pair_from"], u["fate"], u["g"], u["z"], u["zone_from"],
               str(u["year"]) if u["year"] else "", u["capacity"], u["match"], u["reason"]] for u in units]
    write_csv(fleet_path, header, fleet)
    write_csv(avail_path, aheader, avail)
    write_csv(traj_path, theader, traj)
    write_csv(os.path.join(extracted, "operating_dispatchable_report.csv"), REPORT, report)
    summary(units, fleet, col, avail, traj, pools, pooled, commissions, fills, fleet_mw)


def summary(units, fleet, col, avail, traj, pools, pooled, commissions, fills, fleet_mw):
    """What was done, on the console: counts, a table by country and fuel, every
    duplicate of the window, every commission, every fill, every name match the
    capacity rejected, every pool, every skip, the Status 1 rows still at 0 MW."""
    added = [u for u in units if u["fate"] in ("added", "pooled")]
    older = [u for u in units if u["year"] is not None and u["year"] < ADD_FROM]

    def count(us, *fates):
        return sum(1 for u in us if u["fate"] in fates)
    print("GEM operating units other than solar and wind, seven countries  %d units %8.1f MW"
          % (len(units), sum(u["mw"] for u in units)))
    print("  started before %d  %d units %8.1f MW: %d fill a row, %d duplicate a row, %d inside the table, "
          "%d skipped, captive or out, %d added by the mapping"
          % (ADD_FROM, len(older), sum(u["mw"] for u in older), count(older, "filled"), count(older, "duplicate"),
             count(older, "table"), count(older, "skip", "captive", "out"), count(older, "added", "pooled")))
    print("fleet units          %d" % len(fleet))
    print("existing (Status 1)  %d" % sum(1 for r in fleet if r[col["Status"]] == "1"))
    print("rows added           %d named, %d pooled from %d units, %.1f MW in all"
          % (sum(1 for u in units if u["fate"] == "added"), len(pooled),
             sum(len(m) for m in pooled.values()), sum(u["mw"] for u in added)))
    print("rows commissioned    %d, from %d units, %.1f MW"
          % (len(commissions), sum(len(m) for m in commissions.values()),
             sum(u["mw"] for m in commissions.values() for u in m)))
    print("rows filled          %d, from %d units, %.1f MW"
          % (len(fills), sum(len(m) for m in fills.values()), sum(u["mw"] for m in fills.values() for u in m)))
    print("availability rows    %d" % len(avail))
    print("trajectory rows      %d" % len(traj))
    print("")
    print("country       fuel        GEM MW  added MW  commissioned   filled  duplicate    table  covered"
          "    out  captive/skip")
    for country in sorted({u["country"] for u in units}):
        for fuel in sorted({u["fuel"] or "(none)" for u in units if u["country"] == country}):
            us = [u for u in units if u["country"] == country and (u["fuel"] or "(none)") == fuel]

            def mw(*fates):
                return sum(u["mw"] for u in us if u["fate"] in fates)
            print("%-13s %-10s %8.1f %9.1f %13.1f %8.1f %10.1f %8.1f %8.1f %6.1f %9.1f"
                  % (country, fuel, sum(u["mw"] for u in us), mw("added", "pooled"), mw("commissioned"),
                     mw("filled"), mw("duplicate"), mw("table"), mw("pool-covered"), mw("out"),
                     mw("captive", "skip")))
    print("")
    print("duplicates among the units of %d or later, not added (%d older units duplicate a row too):"
          % (ADD_FROM, count(older, "duplicate")))
    for u in units:
        if u["fate"] == "duplicate" and u["year"] >= ADD_FROM:
            print("  %s %s %s, %s MW %s -> %s, %s MW (%s)"
                  % (u["id"], u["plant"], u["unit"] if u["unit"] != "--" else "", number(str(u["mw"])),
                     u["start"], u["g"], number(str(fleet_mw[u["g"]])), u["match"]))
    print("commissioned, the table's row turned to Status 1:")
    for g, members in commissions.items():
        print("  %s: %s -> %s MW from %s" % (g, ", ".join("%s %s %s" % (u["id"], u["plant"], u["unit"])
                                                          for u in members),
                                             members[0]["capacity"], min(u["year"] for u in members)))
    print("filled, the table's zero-MW row given GEM's capacity and year:")
    for g, members in fills.items():
        print("  %s: %s -> %s MW from %s" % (g, ", ".join("%s %s %s" % (u["id"], u["plant"], u["unit"])
                                                          for u in members),
                                             members[0]["capacity"], min(u["year"] for u in members)))
    print("name matches rejected on capacity or status (added when of %d or later, 'table' before):" % ADD_FROM)
    for u in units:
        if u["match"].startswith("name match"):
            print("  %s %s %s, %s MW: %s" % (u["id"], u["plant"], u["unit"] if u["unit"] != "--" else "",
                                              number(str(u["mw"])), u["match"]))
    print("pools:")
    for p in pools:
        print("  %s %s MW covers %d units, %.1f MW%s"
              % (p["g"], number(str(p["mw"])), len(p["covered"]), sum(mw for _, mw in p["covered"]),
                 ", zone %s" % p["zone"] if p["zone"] else ""))
    print("skipped, captive or outside the model:")
    for u in units:
        if u["fate"] in ("skip", "captive", "out"):
            print("  %s %s %s, %s MW %s, %s: %s" % (u["id"], u["plant"], u["unit"] if u["unit"] != "--" else "",
                                                     number(str(u["mw"])), u["start"] or "undated", u["fate"],
                                                     u["reason"][:100]))
    print("pairs not GEM's own:")
    for u in units:
        if u["fate"] in ("added", "pooled", "filled") and u["pair_from"] not in ("gem_pair", ""):
            print("  %s %s %s -> %s/%s: %s" % (u["id"], u["plant"], u["unit"] if u["unit"] != "--" else "",
                                               u["tech"], u["fuel"], u["pair_from"]))
    print("Status 1 rows still at 0 MW:")
    for r in fleet:
        if r[col["Status"]] == "1" and float(r[col["Capacity"]] or 0) == 0:
            print("  %s %s %s/%s %s-%s" % (r[col["g"]], r[col["z"]], r[col["tech"]], r[col["fuel"]],
                                           r[col["StYr"]], r[col["RetrYr"]]))


if __name__ == "__main__":
    main()
