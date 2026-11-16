# -*- coding: utf-8 -*-
"""Lay the units the national plans name on the fleet: operating units GEM misses,
committed projects not yet under construction, named candidates and storage.

Usage, from the repository root, after build_operating_dispatchable.py:

    python data_build/build_planned.py

Reads:
  data_build/mappings/planned_units.csv       one row per unit added: add (a generator) or storage
  data_build/mappings/planned_overrides.csv   cells set on any unit once every unit is in place
  data_build/mappings/availability.csv        (tech, fuel) -> availability of a thermal unit added
  data_build/mappings/seasons_months.csv      the hours of each season, for annual_gwh
  data_build/mappings/vre_calibration.csv     the observed capacity factor of an existing solar or wind fleet
  data_build/mappings/thermal_maintenance.csv the seasons a country's thermal fleet is repaired in
  data_build/mappings/heat_led_chp.csv        the seasonal ceilings and floors of the heating plants
  data_build/mappings/thermal_energy_calibration.csv  the observed energy of existing thermal
                                              units, by zone, type and fuel or by name, in a year
  data_build/mappings/thermal_plants.csv      the DeCA plant of an added unit (build_costs.read_decks)
  --books, the DeCA AssumptionBooks, Thermal PP sheets: heat rate, VOM and derating of that plant
  data_build/extracted/pGenDataInput.csv      the fleet as build_operating_dispatchable.py left it
  data_build/extracted/pAvailabilityCustom.csv
  data_build/extracted/pStorageDataInput.csv
  data_build/extracted/pCapexTrajectoriesDefault.csv
  data_build/extracted/pFuelPrice.csv         every fuel added must have a price in its country
  data_build/extracted/pVREProfile.csv, pHours.csv   the zone profiles and the hours that weight them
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
  availability_from, which must be given, and annual_gwh, when given, brings that row
  to the unit's own energy: the copied shape is kept and its level moved, the seasons
  capped at 1 as in build_hydro.calibrate. A thermal unit takes availability_from when
  given, else the pair's rate in availability.csv; an existing one mapped to a DeCA plant
  in thermal_plants.csv takes the plant's derating instead, as build_hydro.py gives it to
  the units of the 2020 table.
  storage rows copy the storage unit named in cost_from, a battery candidate, with the
  row's capacity, duration_h, status and years; CapacityMWh is left empty, as in
  build_fleet.py, because input_verification.py refuses a unit that states both a
  duration and an energy and the model computes Capacity x StorageDuration itself. A
  storage unit is available in every season.
  A new (zone, tech, fuel) gets a flat pCapexTrajectoriesDefault row, as in
  build_committed.py.

DeCA COSTS. Since v11e (November 2026) an added unit that thermal_plants.csv maps to a
DeCA plant takes the plant's heat rate and VOM through build_costs.deca_cost, as the
units of the 2020 table do: the efficiency stated, the VOM where DeCA departs from its
3.400 default, else the VOM of cost_from, and on a Kazakh gas plant its own gas
transport on top, the plant's $/MMBtu over its heat rate. heat_rate is then left blank:
one source per cell. A cost_from that is itself a Kazakh gas plant with a transport is
refused, a unit copying its VOM paying that plant's gas transport as its own. The 14
plants of the Kazakh North DeCA carries and neither GEM nor the 2020 table does, 1.3 GW
of oil-field and industrial gas turbines and four captive coal CHPs of Kazakhmys,
ArcelorMittal and SSGPO, are added that way.

THE CALIBRATION, once every unit is in place. A profile is a resource series: it
knows nothing of outages, wake and electrical losses or curtailment. Where a
country's existing solar or wind runs well below its profiles,
mappings/vre_calibration.csv gives the observed capacity factor, and the existing
units, Status 1, whichever script wrote them, take one availability in every season:
the observed factor over the capacity-weighted factor of their zone profiles,
extracted/pVREProfile.csv over the hours of extracted/pHours.csv. Output being
profile times availability times capacity (base.gms:812), the level moves and the
shape stays. It runs after the overrides because they can still move a unit, and
its profile with it: the 600 MW wind row inherited as PAK_KAR_PV_Solar_committed
goes from PAK_KAR to PAK_S there. Committed units and candidates keep 1. Since v11
(November 2026) one row, the Pakistani wind: 0.361 on the PAK_S profile against the
0.254 Ember observed over 2023-2025. Every unit it sets is in the report.

THE MAINTENANCE, once every unit is in place too. A thermal unit carries the forced
and the scheduled outage together, DeCA's 5% and 5%, flat over the five seasons, and
base.gms:806 reads availability as the energy of a season: a Kazakh coal plant was as
short of energy in January as in July, when it is repaired. Since v11b (November 2026)
mappings/thermal_maintenance.csv names the countries whose demand peaks in winter,
Kazakhstan, Kyrgyzstan, Tajikistan and Uzbekistan, and the seasons their thermal
units are repaired in, May to September (Q3a, Q3b). Every thermal unit there, a pair
availability.csv rates, existing or candidate, keeps the forced outage only outside
the window, 0.90 becoming 0.95, and the window takes the rest of its own annual
energy, 0.8307 for 0.90; the year's energy does not move. Turkmenistan, whose demand is
flat to a summer peak, Pakistan, which peaks in summer, and Afghanistan, outside the
DeCA perimeter, are not in the table and keep their flat rows. Every unit it shapes
is in the report.

THE HEAT-LED CHPs, after the maintenance. A district heating plant runs to the heat
load, not to the price of power: Dushanbe CHP-2 is nil from June to August in the
MEWR balance, Bishkek CHP-1 at the hot-water load, about 155 MW, all summer. The model
has no heat demand, and on the DeCA availability alone the v11b run kept both plants
running through the summer of 2026 to export to Uzbekistan: 2.17 TWh of Tajik coal
against the 1.42 MEWR records, 2.70 TWh of Kyrgyz against 1.8 to 1.95. Since v11c
(November 2026) mappings/heat_led_chp.csv gives each plant a ceiling by season, its
observed energy or output over the capacity its units carry together, and every unit
of the plant has its availability lowered to it, the smaller of the two; floor_mw,
Bishkek's 150 MW, goes to MinGenShareAllHours, a floor in every hour (base.gms:837).
The shares hold for every unit of the plant, so a block retired takes its part of the
heat with it. Every unit it moves is in the report.

THE THERMAL ENERGY, last. DeCA's derating is a capacity, what a plant can deliver, not
the energy it does deliver: on it the v11d run burned 83.1 TWh of Kazakh coal in 2026,
the fleet at its seasonal budget all year. Since v11e (November 2026)
mappings/thermal_energy_calibration.csv holds existing units to the energy observed in
a year and its split over the seasons. A row names its units, or the fuels, zones and
techs they pass; the units of the row in service that year, whichever script wrote
them, take in each season one factor for them all, so that capacity times availability
times hours is the energy observed in every season. v11e held the Kazakh coal fleet as
a whole to Ember's 67.1 TWh of 2025; on it the North made 63.8 TWh of coal in 2026 and
sent the South 3.8 TWh where KEGOC records some 15, and the South made up with Zhambyl
GRES at its full budget, 9.1 TWh against the 4.2 it made in 2025. Since v11f the rows
follow Samruk-Energy's balance of 2025 by zone and plant type, 74.7 TWh from the steam
and CHP plants of the North and 9.4 from those of the South, Zhambyl, the Almaty CHPs
and the rest of the South each held apart. The level is the yearly figure, the split
only the shape: the steam rows take Ember's monthly series for Kazakhstan, an estimate
that sums to 71.4 TWh of coal in 2025 against the 67.1 of its yearly data, with the
summer, July to September, at three quarters of the winter; the gas turbines take the
hours of each season, no monthly series being published for them. The factor
multiplies the maintenance shape and takes its place, an observed energy carrying the
repairs already; the units of a row keep DeCA's ratios to one another. A factor above 1
is refused, the units then falling short of the observation at their full budget, and
so is a heat-led unit, its ceilings being observed already. Committed units and
candidates keep the maintenance shape. Every unit it sets is in the report. One
consequence to keep in mind when reading the reserve: main.gms:701 takes the same Q1
cell as the firm capacity of a thermal unit for the zonal planning reserve, so a unit
held to its observed energy counts there for its winter energy over the winter hours,
less than it can put on the bars at the peak.

IDEMPOTENT. The units named in planned_units.csv are dropped from the four tables
before they are added again, the calibration sets its value rather than scaling the
one it finds, the maintenance leaves a row already in its shape as it is, a heat-led
row an earlier run capped and the row of a unit the thermal energy holds included, the
ceilings take the smaller value, and the thermal energy finds its units at the observed
energy already and leaves them, so a second run writes the same tables. One exception
since v11: ASTANA-3_CHP_committed and TCHIMKENT_CHP_NEW_committed, and since v11e
AKTOBE_CHP_deca and KOSTANAY_KTEK_CHP_deca, copy their costs from KAZ_S_CHP_Gas_cand,
which planned_overrides.csv then drops, so a second run stops on the missing cost
source; run the chain again from build_fleet.py instead.

ORPHANS. build_hydro.py writes an availability row for every unit of the 2020
table, so a unit that unit_overrides.csv drops in build_fleet.py left its row
behind. Since v11 (November 2026) a row whose unit is in neither pGenDataInput
nor pStorageDataInput is dropped before the tables are written.
"""

import argparse
import os

from build_committed import (COMBUSTIBLE, VARIABLE, cost_source, index, next_model_year,
                             number, rate_lookup, read_csv, records, retire_year, write_csv)
from build_costs import carries_transport, deca_cost, deca_plant, read_decks
from build_hydro import annual, seasons, settle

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


def to_energy(g, values, gwh, mw, season_set):
    """A copied seasonal row brought to an annual energy, its shape kept.

    The level moves by one factor, solved with the seasons capped at 1 (build_hydro.settle),
    so the unit delivers gwh a year from mw. Returns the row and the capacity factor.
    """
    shape = [float(v) for v in values]
    level = annual(shape, season_set)
    if mw <= 0 or level <= 0:
        raise ValueError("%s: annual_gwh needs a capacity and a copied row above zero" % g)
    target = gwh * 1e3 / (mw * sum(h for _, _, h in season_set))
    f = settle([(1.0, shape)], target, target / level, season_set)
    return ["{0:.6g}".format(min(v * f, 1.0)) for v in shape], target


def profile_cf(extracted):
    """The capacity factor of each zone's solar and wind profile over the year, every
    representative hour weighted by pHours."""
    hheader, hrows = read_csv(os.path.join(extracted, "pHours.csv"))
    hcol = index(hheader)
    steps = [n for n in hheader if n not in ("q", "d")]
    hours = {(r[hcol["q"]], r[hcol["d"]]): [float(r[hcol[t]]) for t in steps] for r in hrows}
    total = sum(sum(h) for h in hours.values())
    pheader, prows = read_csv(os.path.join(extracted, "pVREProfile.csv"))
    pcol = index(pheader)
    energy = {}
    for r in prows:
        weights = hours[(r[pcol["q"]], r[pcol["d"]])]
        key = (r[pcol["z"]], r[pcol["tech"]])
        energy[key] = energy.get(key, 0.0) + sum(float(r[pcol[t]]) * w for t, w in zip(steps, weights))
    return {key: e / total for key, e in energy.items()}


def calibrate(specs, fleet, col, avail, model_zones, cf):
    """The existing units of a country, or of a zone, and a technology brought to an
    observed capacity factor: one availability in every season, the observed factor over
    the capacity-weighted factor of their zone profiles. Set, not multiplied, so a second
    run writes the same rows. Returns, per row of the mapping, its units, their capacity,
    the factor of their profiles, the availability written and the one it replaced."""
    by_unit = {r[0]: r for r in avail}
    keys, seen, done = set(), set(), []
    for s in specs:
        scope, tech, target = s["scope"].strip(), s["tech"].strip(), float(s["cf"])
        if not s["source"].strip():
            raise ValueError("vre_calibration.csv: %s %s names no source" % (scope, tech))
        if (scope, tech) in keys:
            raise ValueError("vre_calibration.csv: %s %s declared twice" % (scope, tech))
        keys.add((scope, tech))
        units = [r for r in fleet if r[col["Status"]] == "1" and r[col["tech"]].strip() == tech
                 and scope in (r[col["z"]].strip(), model_zones[r[col["z"]].strip()])]
        mw = sum(float(r[col["Capacity"]] or 0) for r in units)
        if mw <= 0:
            raise KeyError("vre_calibration.csv: no existing %s capacity in %s" % (tech, scope))
        for r in units:
            g, zone = r[col["g"]], r[col["z"]].strip()
            if (zone, tech) not in cf:
                raise KeyError("%s: pVREProfile has no %s profile for %s" % (g, tech, zone))
            if g in seen:
                raise ValueError("%s: calibrated by two rows of vre_calibration.csv" % g)
            seen.add(g)
            if g not in by_unit:
                raise KeyError("%s has no row in pAvailabilityCustom" % g)
            if len(set(by_unit[g][1:])) != 1:
                raise ValueError("%s: the availability varies by season, the calibration expects "
                                 "the flat row of solar and wind" % g)
        base = sum(float(r[col["Capacity"]] or 0) * cf[(r[col["z"]].strip(), tech)] for r in units) / mw
        factor = target / base
        if not 0 < factor <= 1:
            raise ValueError("vre_calibration.csv: %s %s observed at %s against %.3f on the profiles; "
                             "above 1 the units would run past the profile" % (scope, tech, s["cf"], base))
        value = "%.4f" % factor
        was = {}
        for r in units:
            row = by_unit[r[col["g"]]]
            was[r[col["g"]]] = row[1]
            row[1:] = [value] * (len(row) - 1)
        done.append((s, units, mw, base, value, was))
    return done


def capped(cells, names, window, inside, outside, ceiling):
    """True if a row is the maintenance shape of one level under the ceilings of a
    heat-led plant, as an earlier run wrote it: no season above its ceiling, and the
    seasons below it, or uncapped, on one level of the shape."""
    levels = []
    for q, v, c in zip(names, cells, ceiling):
        v = float(v)
        if c is not None and v > c * (1 + 1e-5) + 1e-9:
            return False
        if c is None or v < c * (1 - 1e-5) - 1e-9:
            levels.append(v / (inside if q in window else outside))
    return len(set(cells)) > 1 and (not levels or max(levels) - min(levels) <= 1e-4 * max(levels))


def window_shape(s, season_set):
    """The window of a row of mappings/thermal_maintenance.csv and the factors a flat
    row takes outside and inside it: outside keeps the forced outage only,
    (1 - forced) / (1 - forced - scheduled), and inside takes what is left of the year.
    Returns (window, outside, inside)."""
    names = [q for q, _, _ in season_set]
    hours = dict((q, h) for q, _, h in season_set)
    total = sum(hours.values())
    country = s["country"].strip()
    window = [q.strip() for q in s["window"].split(",") if q.strip()]
    forced, scheduled = float(s["forced"]), float(s["scheduled"])
    if not window or len(window) >= len(names) or any(q not in hours for q in window):
        raise ValueError("thermal_maintenance.csv: %s window %s is not a strict subset of "
                         "the seasons %s" % (country, s["window"], ", ".join(names)))
    outside = (1.0 - forced) / (1.0 - forced - scheduled)
    h_in = sum(hours[q] for q in window)
    inside = (total - outside * (total - h_in)) / h_in
    if not 0.0 <= inside <= 1.0 <= outside:
        raise ValueError("thermal_maintenance.csv: %s, a %.0f h window cannot hold a "
                         "scheduled rate of %s" % (country, h_in, s["scheduled"]))
    return window, outside, inside


def maintain(specs, fleet, col, avail, model_zones, rates, season_set, caps, deeper):
    """The scheduled outage of a country's thermal fleet moved into its maintenance window.

    availability.csv and the DeCA derating carry the forced and the scheduled outage
    rates together, flat over the year, and base.gms:806 reads availability as the
    energy budget of each season. For every thermal unit, a pair availability.csv
    rates, of a country of mappings/thermal_maintenance.csv, the seasons outside the
    window keep the forced outage only, v x (1 - forced) / (1 - forced - scheduled),
    and the window takes what is left of the unit's own annual energy, which does not
    move. A flat row is shaped and a row already in that shape is left as it is, so a
    second run writes the same rows, a heat-led unit's row capped after the shaping
    included (caps, from heat_caps), and so is any row of a unit of deeper, the units
    energy_calibration holds to the energy observed season by season, which an earlier
    run set; any other shape is refused. Returns, per unit shaped, the row of the
    mapping, the fleet row, the availability before and after.
    """
    names = [q for q, _, _ in season_set]
    by_unit = {r[0]: r for r in avail}
    countries = set(model_zones.values())
    seen, done = set(), []
    for s in specs:
        country = s["country"].strip()
        if not s["source"].strip():
            raise ValueError("thermal_maintenance.csv: %s names no source" % country)
        if country in seen:
            raise ValueError("thermal_maintenance.csv: %s declared twice" % country)
        seen.add(country)
        if country not in countries:
            raise KeyError("thermal_maintenance.csv: %s is not a country of zcmap.csv" % country)
        window, outside, inside = window_shape(s, season_set)
        for r in fleet:
            zone, tech, fuel = r[col["z"]].strip(), r[col["tech"]].strip(), r[col["fuel"]].strip()
            if model_zones[zone] != country:
                continue
            try:
                rate_lookup(rates, tech, fuel)
            except KeyError:
                continue   # hydro, solar, wind: the column is the resource, not an outage
            g = r[col["g"]]
            if g not in by_unit:
                raise KeyError("%s has no row in pAvailabilityCustom" % g)
            row = by_unit[g]
            if g in deeper and len(set(row[1:])) != 1:
                continue   # shaped, then held to its observed energy by energy_calibration, in an earlier run
            cells = dict(zip(names, row[1:]))
            ins = {cells[q] for q in window}
            outs = {cells[q] for q in names if q not in window}
            if len(ins) == 1 and len(outs) == 1 and ins != outs:
                a, b = float(next(iter(ins))), float(next(iter(outs)))
                if b > 0 and abs(a / b - inside / outside) < 1e-4:
                    continue   # shaped by an earlier run
            if g in caps and capped(row[1:], names, window, inside, outside, caps[g]):
                continue   # shaped, then capped by heat_led, in an earlier run
            if len(set(row[1:])) != 1:
                raise ValueError("%s: the availability varies by season (%s), which this pass "
                                 "did not write; it expects the flat row of a thermal unit"
                                 % (g, ", ".join(row[1:])))
            level = float(row[1])
            if level * outside > 1.0:
                raise ValueError("%s: %s outside the window would exceed 1" % (g, row[1]))
            was = row[1]
            row[1:] = ["{0:.6g}".format(level * (inside if q in window else outside))
                       for q in names]
            done.append((s, r, was, list(row[1:])))
    return done


def heat_caps(specs, fleet, col, season_set):
    """The ceilings and floors of the heat-led plants of mappings/heat_led_chp.csv.

    A row is a plant: its units, basis_mw, the capacity they carry together, checked
    against the fleet so that the row cannot outlive a change of capacity, and per
    season the energy the plant produced, unit gwh, or the output it ran at, unit mw,
    a blank season being left uncapped; floor_mw, when given, the output it does not go
    below. A ceiling is that energy or output as a share of basis_mw, which every unit
    of the plant takes. Returns {g: ceilings, None where uncapped}, {g: floor share}
    and, per row of the mapping, its units, their capacity, the ceilings and the floor.
    """
    names = [q for q, _, _ in season_set]
    hours = dict((q, h) for q, _, h in season_set)
    by_g = {r[col["g"]]: r for r in fleet}
    caps, floors, plants = {}, {}, []
    for s in specs:
        plant, unit, units = s["plant"].strip(), s["unit"].strip(), s["units"].split()
        if not s["source"].strip():
            raise ValueError("heat_led_chp.csv: %s names no source" % plant)
        if unit not in ("gwh", "mw"):
            raise ValueError("heat_led_chp.csv: %s, unit is gwh or mw, not %r" % (plant, unit))
        missing = [g for g in units if g not in by_g]
        if not units or missing:
            raise KeyError("heat_led_chp.csv: %s names %s, not in the fleet"
                           % (plant, ", ".join(missing) or "no unit"))
        basis = float(s["basis_mw"])
        mw = sum(float(by_g[g][col["Capacity"]] or 0) for g in units)
        if abs(mw - basis) > 0.5:
            raise ValueError("heat_led_chp.csv: %s on a basis of %s MW, its units carry %.1f MW"
                             % (plant, s["basis_mw"], mw))
        ceiling = []
        for q in names:
            v = s[q].strip()
            if not v:
                ceiling.append(None)
                continue
            share = float(v) * 1e3 / (basis * hours[q]) if unit == "gwh" else float(v) / basis
            if not 0.0 <= share <= 1.0:
                raise ValueError("heat_led_chp.csv: %s, %s %s %s is a share of %.3f of %s MW"
                                 % (plant, q, v, unit, share, s["basis_mw"]))
            ceiling.append(share)
        floor = float(s["floor_mw"]) / basis if s["floor_mw"].strip() else None
        if floor is not None and not 0.0 < floor <= min([c for c in ceiling if c is not None] + [1.0]):
            raise ValueError("heat_led_chp.csv: %s, a floor of %s MW above a ceiling"
                             % (plant, s["floor_mw"]))
        for g in units:
            if g in caps:
                raise ValueError("heat_led_chp.csv: %s in two rows" % g)
            caps[g] = ceiling
            if floor is not None:
                floors[g] = floor
        plants.append((s, units, mw, ceiling, floor))
    return caps, floors, plants


def heat_led(caps, floors, fleet, col, avail):
    """The availability of each heat-led unit lowered to its plant's ceiling, season by
    season, and its floor written to MinGenShareAllHours, which base.gms:837 applies in
    every hour. The smaller of the two values, not a product, so a second run writes the
    same row; a floor above what a season allows is refused, the model having no
    solution then. Returns, per unit, the fleet row, the availability before and after,
    and MinGenShareAllHours before and after."""
    by_unit = {r[0]: r for r in avail}
    by_g = {r[col["g"]]: r for r in fleet}
    done = []
    for g, ceiling in caps.items():
        if g not in by_unit:
            raise KeyError("%s has no row in pAvailabilityCustom" % g)
        row, unit = by_unit[g], by_g[g]
        was, floor_was = list(row[1:]), unit[col["MinGenShareAllHours"]]
        row[1:] = [v if c is None or float(v) <= c else "{0:.6g}".format(c)
                   for v, c in zip(row[1:], ceiling)]
        if g in floors:
            if floors[g] > min(float(v) for v in row[1:]):
                raise ValueError("%s: a floor of %.4f above the availability of a season (%s)"
                                 % (g, floors[g], ", ".join(row[1:])))
            unit[col["MinGenShareAllHours"]] = "%.4f" % floors[g]
        done.append((unit, was, list(row[1:]), floor_was, unit[col["MinGenShareAllHours"]]))
    return done


def energy_scope(specs, fleet, col, model_zones, rates):
    """The units of each row of mappings/thermal_energy_calibration.csv.

    A row has a name and a country, and names either its units, by g, or the filters
    they pass: fuels, and zones and techs where given, each a comma list, a blank one
    passing every unit. The units are the existing ones, Status 1, of the country, in
    service in the row's year, StYr to RetrYr inclusive (main.gms:882), a blank RetrYr
    in service, on a pair availability.csv rates. A unit named must be one of them, a
    filter value must match one of them, so a misspelt name stops the build, and a unit
    is in one row at most, so no two rows set the same cells. Returns [(row, units)]."""
    countries = set(model_zones.values())
    names, taken, scope = set(), {}, []
    for s in specs:
        name, country, year = s["name"].strip(), s["country"].strip(), int(s["year"])
        listed = dict((c, [v.strip() for v in (s.get(c) or "").split(",") if v.strip()])
                      for c in ("zones", "techs", "fuels", "units"))
        if not name or name in names:
            raise ValueError("thermal_energy_calibration.csv: every row needs a name of its own (%r)"
                             % name)
        names.add(name)
        if not s["source"].strip():
            raise ValueError("thermal_energy_calibration.csv: %s names no source" % name)
        if country not in countries:
            raise KeyError("thermal_energy_calibration.csv: %s, %s is not a country of zcmap.csv"
                           % (name, country))
        if listed["units"] and (listed["zones"] or listed["techs"] or listed["fuels"]):
            raise ValueError("thermal_energy_calibration.csv: %s names its units and filters as "
                             "well; one of the two" % name)
        if not listed["units"] and not listed["fuels"]:
            raise ValueError("thermal_energy_calibration.csv: %s names neither its units nor its "
                             "fuels" % name)
        stray = [z for z in listed["zones"] if model_zones.get(z) != country]
        if stray:
            raise KeyError("thermal_energy_calibration.csv: %s, %s is not a zone of %s"
                           % (name, ", ".join(stray), country))
        units = []
        for r in fleet:
            g, zone = r[col["g"]], r[col["z"]].strip()
            tech, fuel = r[col["tech"]].strip(), r[col["fuel"]].strip()
            if listed["units"]:
                if g not in listed["units"]:
                    continue
            elif ((listed["zones"] and zone not in listed["zones"])
                  or (listed["techs"] and tech not in listed["techs"]) or fuel not in listed["fuels"]):
                continue
            end = r[col["RetrYr"]].strip()
            if (model_zones[zone] != country or int(float(r[col["Status"]] or 0)) != 1
                    or int(float(r[col["StYr"]])) > year or (end and int(float(end)) < year)):
                if listed["units"]:
                    raise ValueError("thermal_energy_calibration.csv: %s names %s, not an existing "
                                     "unit of %s in service in %d" % (name, g, country, year))
                continue
            rate_lookup(rates, tech, fuel)   # thermal, or KeyError
            if g in taken:
                raise ValueError("thermal_energy_calibration.csv: %s is in %s and in %s"
                                 % (g, taken[g], name))
            taken[g] = name
            units.append(r)
        found = dict((c, set(r[col[k]].strip() for r in units))
                     for c, k in (("zones", "z"), ("techs", "tech"), ("fuels", "fuel"), ("units", "g")))
        unmatched = ["%s %s" % (c, v) for c in ("zones", "techs", "fuels", "units")
                     for v in listed[c] if v not in found[c]]
        if unmatched:
            raise KeyError("thermal_energy_calibration.csv: %s, no existing unit in %d for %s"
                           % (name, year, ", ".join(unmatched)))
        scope.append((s, units))
    return scope


def energy_calibration(scope, avail, col, season_set, caps):
    """Each row's units held, season by season, to the energy observed in its year.

    The row of mappings/thermal_energy_calibration.csv gives the year's energy, twh,
    and its split, one column per season of seasons_months.csv, in any unit: the split
    is normalised, so the level comes from twh and the shape alone from the columns. In
    each season q one factor for all the units of the row, k_q = twh x split_q over sum
    cap x a_q x hours_q, multiplies the availability a_q each unit carries, so that
    their energy at most in q, capacity x availability x hours, is the energy observed
    in q (base.gms:806 reads availability as the energy budget of a season). The units
    keep their ratios to one another, and k_q takes the place of the maintenance shape
    the row had. A k_q above 1 is refused, the units then falling short of the
    observation at the budget they carry, and so is a heat-led unit, its ceilings being
    observed already. A season whose units make the observed energy already, to 1e-5,
    is left as it is, the six significant digits the cells are written to included, so
    a second run writes the same rows. Returns, per row, its units, their capacity, the
    energy at most before and after in TWh, k by season, and per unit its row before.
    """
    names = [q for q, _, _ in season_set]
    hours = dict((q, h) for q, _, h in season_set)
    by_unit = {r[0]: r for r in avail}
    done = []
    for s, units in scope:
        name = s["name"].strip()
        if not s.get("shape_source", "").strip():
            raise ValueError("thermal_energy_calibration.csv: %s names no source for its split"
                             % name)
        missing = [q for q in names if not (s.get(q) or "").strip()]
        if missing:
            raise KeyError("thermal_energy_calibration.csv: %s gives no split for %s"
                           % (name, ", ".join(missing)))
        split = dict((q, float(s[q])) for q in names)
        if min(split.values()) <= 0:
            raise ValueError("thermal_energy_calibration.csv: %s, every season needs a positive "
                             "split" % name)
        whole = sum(split.values())
        target = dict((q, float(s["twh"]) * 1e6 * split[q] / whole) for q in names)
        mw = 0.0
        energy = dict((q, 0.0) for q in names)
        for r in units:
            g = r[col["g"]]
            if g in caps:
                raise ValueError("%s: a heat-led unit, its ceilings observed already; it cannot "
                                 "be held to the energy of %s" % (g, name))
            if g not in by_unit:
                raise KeyError("%s has no row in pAvailabilityCustom" % g)
            cap = float(r[col["Capacity"]] or 0)
            mw += cap
            for q, v in zip(names, by_unit[g][1:]):
                energy[q] += cap * float(v) * hours[q]
        k = dict((q, target[q] / energy[q] if energy[q] > 0 else float("inf")) for q in names)
        short = [q for q in names if k[q] > 1.0 + 1e-5]
        if short:
            raise ValueError("thermal_energy_calibration.csv: %s in %s falls short of the energy "
                             "observed at the budget its units carry in %s"
                             % (name, s["year"],
                                ", ".join("%s (%.3f TWh observed, %.3f at most)"
                                          % (q, target[q] / 1e6, energy[q] / 1e6) for q in short)))
        was = {}
        for r in units:
            g = r[col["g"]]
            row = by_unit[g]
            was[g] = list(row[1:])
            row[1:] = [v if abs(k[q] - 1.0) <= 1e-5 else "{0:.6g}".format(float(v) * k[q])
                       for q, v in zip(names, row[1:])]
        after = sum(float(r[col["Capacity"]] or 0)
                    * sum(float(v) * hours[q] for q, v in zip(names, by_unit[r[col["g"]]][1:]))
                    for r in units) / 1e6
        done.append((s, units, mw, sum(energy.values()) / 1e6, after, k, was))
    return done


def main():
    ap = argparse.ArgumentParser(description="Add the units the national plans name.")
    ap.add_argument("--target", default=os.path.join("epm", "input", "data_casa"))
    ap.add_argument("--books", default=os.path.join("..", "data_collection", "Mercados"),
                    help="the DeCA AssumptionBooks, relative to the repository root, as for build_costs.py")
    args = ap.parse_args()

    maps = os.path.join(HERE, "mappings")
    extracted = os.path.join(HERE, "extracted")
    target = os.path.join(REPO, args.target)
    thermal_map, decks = read_decks(maps, args.books)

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
    season_set = seasons(os.path.join(maps, "seasons_months.csv"))
    if [q.strip() for q in aheader[1:]] != [q for q, _, _ in season_set]:
        raise ValueError("pAvailabilityCustom.csv seasons %s are not those of "
                         "seasons_months.csv" % aheader[1:])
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
            held = deca_plant(thermal_map, decks, src[col["g"]])
            if held is not None and carries_transport(held[0], held[2], src[col["fuel"]]):
                raise ValueError("%s: the VOM of %s carries the gas transport of %s %s, which a unit "
                                 "copying it would pay as its own" % (g, cost_from, held[0], held[1]))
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
            matched = deca_plant(thermal_map, decks, g)
            if matched is not None:
                cc, plant, stated = matched
                if s["heat_rate"].strip():
                    raise ValueError("%s: heat_rate is given and thermal_plants.csv maps the unit to "
                                     "DeCA %s %s; one source per cell" % (g, cc, plant))
                base = float(src[col["VOM"]]) if src[col["VOM"]].strip() else 0.0
                hr, vom, _term, _why = deca_cost(cc, plant, stated, fuel, base, "the VOM of " + cost_from)
                row[col["HeatRate"]] = "{0:.4f}".format(hr)
                row[col["VOM"]] = "{0:.4f}".format(vom)
                cost_from += "; heat rate and VOM from DeCA %s %s" % (cc, plant)
            elif s["heat_rate"].strip():
                row[col["HeatRate"]] = s["heat_rate"].strip()
            fleet.append(row)
            by_g[g] = row

            av_from = s["availability_from"].strip()
            energy = (s.get("annual_gwh") or "").strip()
            if energy and not av_from:
                raise ValueError("%s: annual_gwh rescales the row of availability_from, "
                                 "which is not given" % g)
            if matched is not None and status == "1" and av_from:
                raise ValueError("%s: availability_from is given and thermal_plants.csv maps the unit "
                                 "to DeCA %s %s, whose derating it takes; one source per cell"
                                 % (g, matched[0], matched[1]))
            if av_from:
                if av_from not in by_av:
                    raise KeyError("%s: availability_from %s has no row" % (g, av_from))
                values = by_av[av_from][1:]
                if energy:
                    values, cf = to_energy(g, values, float(energy), float(capacity),
                                           season_set)
                    av_from = "%s, rescaled to %s GWh a year (%.3f)" % (av_from, energy, cf)
                avail.append([g] + values)
            elif tech in VARIABLE:
                avail.append([g] + ["1"] * (len(aheader) - 1))
                av_from = "1 in every season"
            elif tech == "HY":
                raise ValueError("%s: a hydro unit needs availability_from" % g)
            elif matched is not None and status == "1":
                # An existing unit takes its plant's derating, flat, as build_hydro.py gives
                # the units of the 2020 table; the maintenance below shapes it.
                if matched[2][3] is None:
                    raise ValueError("%s: DeCA %s %s states no available capacity to derate it by"
                                     % (g, matched[0], matched[1]))
                value = "{0:.6g}".format(matched[2][3])
                avail.append([g] + [value] * (len(aheader) - 1))
                av_from = "DeCA %s %s, %s in every season" % (matched[0], matched[1], value)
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

    # ---- the existing solar and wind brought to an observed capacity factor ---------
    calibrated = calibrate(records(os.path.join(maps, "vre_calibration.csv")), fleet, col, avail,
                           model_zones, profile_cf(extracted))
    for s, units, mw, base, value, was in calibrated:
        for r in units:
            g, zone = r[col["g"]], r[col["z"]].strip()
            line = dict((k, "") for k in REPORT)
            line.update(kind="calibration", g=g, country=model_zones[zone], z=zone, tech=r[col["tech"]],
                        fuel=r[col["fuel"]], status=r[col["Status"]], capacity=r[col["Capacity"]],
                        StYr=r[col["StYr"]], RetrYr=r[col["RetrYr"]], column="availability",
                        was=was[g], now=value, source=s["source"],
                        note="%s %s, %d units, %.0f MW: %.3f on the profiles, %s observed"
                             % (s["scope"], s["tech"], len(units), mw, base, s["cf"]))
            report.append([line[k] for k in REPORT])

    # ---- the scheduled maintenance moved between heating seasons ---------------------
    # After the overrides, which can still move a unit to another zone, so every
    # thermal unit is shaped by the country it ends in, whichever script wrote it. The
    # heat-led ceilings are read first: the maintenance must know a row they capped.
    # The units of the thermal energy are read too: the maintenance must know a row it set.
    caps, floors, plants = heat_caps(records(os.path.join(maps, "heat_led_chp.csv")), fleet, col,
                                     season_set)
    maint_specs = records(os.path.join(maps, "thermal_maintenance.csv"))
    scope = energy_scope(records(os.path.join(maps, "thermal_energy_calibration.csv")), fleet, col,
                         model_zones, rates)
    maintained = maintain(maint_specs, fleet, col, avail, model_zones, rates, season_set, caps,
                          set(r[col["g"]] for _, units in scope for r in units))
    for s, r, was, now in maintained:
        zone = r[col["z"]].strip()
        line = dict((k, "") for k in REPORT)
        line.update(kind="maintenance", g=r[col["g"]], country=model_zones[zone], z=zone,
                    tech=r[col["tech"]], fuel=r[col["fuel"]], status=r[col["Status"]],
                    capacity=r[col["Capacity"]], StYr=r[col["StYr"]], RetrYr=r[col["RetrYr"]],
                    column="availability", was=was,
                    now=", ".join("%s %s" % (q, v) for (q, _, _), v in zip(season_set, now)),
                    source=s["source"],
                    note="%s forced and %s scheduled, the scheduled outage of the year in %s"
                         % (s["forced"], s["scheduled"], s["window"]))
        report.append([line[k] for k in REPORT])

    # ---- the heating plants held to the heat load ------------------------------------
    # After the maintenance, whose shape the ceilings cut where they are lower.
    heated = heat_led(caps, floors, fleet, col, avail)
    plant_of = dict((g, s) for s, units, _, _, _ in plants for g in units)
    for r, was, now, floor_was, floor_now in heated:
        g, zone = r[col["g"]], r[col["z"]].strip()
        s = plant_of[g]
        for column, before, after in (
                ("availability", ", ".join("%s %s" % (q, v) for (q, _, _), v in zip(season_set, was)),
                 ", ".join("%s %s" % (q, v) for (q, _, _), v in zip(season_set, now))),
                ("MinGenShareAllHours", floor_was, floor_now)):
            if before == after:
                continue
            line = dict((k, "") for k in REPORT)
            line.update(kind="heat_led", g=g, country=model_zones[zone], z=zone, tech=r[col["tech"]],
                        fuel=r[col["fuel"]], status=r[col["Status"]], capacity=r[col["Capacity"]],
                        StYr=r[col["StYr"]], RetrYr=r[col["RetrYr"]], column=column, was=before,
                        now=after, source=s["source"],
                        note="%s, %s MW, ceilings in %s%s" % (
                            s["plant"], s["basis_mw"], s["unit"],
                            ", floor %s MW" % s["floor_mw"] if s["floor_mw"].strip() else ""))
            report.append([line[k] for k in REPORT])

    # ---- the existing thermal fleet held to its observed energy ----------------------
    # Last: it replaces the shape the maintenance gave, and refuses the heat-led units.
    energised = energy_calibration(scope, avail, col, season_set, caps)
    av_now = {r[0]: r for r in avail}
    for s, units, mw, before, after, factor, was in energised:
        for r in units:
            g, zone = r[col["g"]], r[col["z"]].strip()
            now = av_now[g][1:]
            line = dict((k, "") for k in REPORT)
            line.update(kind="energy_calibration", g=g, country=model_zones[zone], z=zone,
                        tech=r[col["tech"]], fuel=r[col["fuel"]], status=r[col["Status"]],
                        capacity=r[col["Capacity"]],
                        energy_mwh="%.0f" % (float(r[col["Capacity"]] or 0)
                                             * sum(float(v) * h for v, (_, _, h) in zip(now, season_set))),
                        StYr=r[col["StYr"]], RetrYr=r[col["RetrYr"]], column="availability",
                        was=", ".join("%s %s" % (q, v) for (q, _, _), v in zip(season_set, was[g])),
                        now=", ".join("%s %s" % (q, v) for (q, _, _), v in zip(season_set, now)),
                        source=s["source"] + "; split: " + s["shape_source"],
                        note="%s (%s) in %s, %d units, %.0f MW: %s TWh observed against %.2f at most "
                             "on the maintenance shape; by season times %s"
                             % (s["name"], s["country"], s["year"], len(units), mw, s["twh"], before,
                                ", ".join("%s %.4f" % (q, factor[q]) for q, _, _ in season_set)))
            report.append([line[k] for k in REPORT])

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
    units = {r[col["g"]] for r in fleet} | {r[scol["g"]] for r in stor}
    orphans = sorted(r[0] for r in avail if r[0] not in units)
    avail = [r for r in avail if r[0] in units]

    write_csv(paths["pGenDataInput"], header, fleet)
    write_csv(paths["pAvailabilityCustom"], aheader, avail)
    write_csv(paths["pStorageDataInput"], sheader, stor)
    write_csv(paths["pCapexTrajectoriesDefault"], theader, traj)
    write_csv(os.path.join(extracted, "planned_report.csv"), REPORT, report)

    print("planned units   %d (%d generators, %d storage)"
          % (len(specs), sum(1 for s in specs if s["action"] == "add"),
             sum(1 for s in specs if s["action"] == "storage")))
    print("overrides       %d cells, %d units dropped" % (len(overrides) - len(dropped), len(dropped)))
    print("orphan rows     %d availability rows of units in no table dropped%s"
          % (len(orphans), ": " + ", ".join(orphans) if orphans else ""))
    for s, units, mw, base, value, was in calibrated:
        print("calibrated      %s %s, %d existing units, %.0f MW: %.3f on the profiles, %s observed, "
              "availability %s in every season" % (s["scope"], s["tech"], len(units), mw, base, s["cf"], value))
    for country in sorted({s["country"] for s, _, _, _ in maintained}):
        units = [r for s, r, _, _ in maintained if s["country"] == country]
        # A candidate's Capacity is the most it may build, not a plant: counted, not summed.
        built = [r for r in units if int(float(r[col["Status"]] or 0)) in (1, 2)]
        print("maintenance     %s, %d existing and committed thermal units, %.0f MW, and %d candidates: "
              "the scheduled outage moved into %s"
              % (country, len(built), sum(float(r[col["Capacity"]] or 0) for r in built),
                 len(units) - len(built),
                 next(s["window"] for s, _, _, _ in maintained if s["country"] == country)))
    av_rows = {r[0]: r for r in avail}
    cap_of = {r[col["g"]]: float(r[col["Capacity"]] or 0) for r in fleet}
    for s, units, mw, ceiling, floor in plants:
        gwh = sum(cap_of[g] * sum(float(v) * h for v, (_, _, h) in zip(av_rows[g][1:], season_set))
                  for g in units) / 1e3
        print("heat-led        %s, %d unit%s, %.0f MW: ceilings %s%s, at most %.0f GWh a year"
              % (s["plant"], len(units), "" if len(units) == 1 else "s", mw,
                 ", ".join("%s %.4g" % (q, c) for (q, _, _), c in zip(season_set, ceiling) if c is not None),
                 ", floor %.4f in every hour" % floor if floor is not None else "", gwh))
    for s, units, mw, before, after, factor, was in energised:
        print("energy          %s (%s) in %s, %d existing units, %.0f MW: %.2f TWh at most on the "
              "maintenance shape, %s observed; by season times %s, %.2f TWh at most"
              % (s["name"], s["country"], s["year"], len(units), mw, before, s["twh"],
                 ", ".join("%s %.4f" % (q, factor[q]) for q, _, _ in season_set), after))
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
