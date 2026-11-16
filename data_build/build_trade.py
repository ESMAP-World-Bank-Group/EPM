# -*- coding: utf-8 -*-
"""Expand the corridor, contract and candidate-line tables into the EPM trade resources.

    python data_build/build_trade.py

Reads:
    mappings/seasons_months.csv          the season set, and the months behind each season
    mappings/corridors.csv               one line per directed corridor, hand-edited
    mappings/contracts.csv               one line per contracted leg: its window of months
    mappings/contract_volumes.csv        the contracted energy, by leg, component and year
    mappings/historical_trade.csv        the corridors held to an observed annual volume
    mappings/transmission_candidates.csv the lines the model may build
    <target>/y.csv                       the model years
    <reference>/trade/pLossFactorInternal.csv   the 2020 losses, 49 directed pairs
    mappings/losses.csv                  the pairs whose loss is not the inherited value

Writes:
    extracted/pTransferLimit.csv         taken as is by the build
    extracted/pContractedTradeFlag.csv   same
    extracted/pContractedTradeEnergy.csv same
    extracted/pMinImport.csv             same: the all-year part of a contract
    extracted/pHistoricalTradeFlag.csv   same: the corridors of historical_trade.csv
    extracted/pMaxAnnualTransfer.csv     same: their annual cap, GWh
    extracted/pNewTransmission.csv       same
    extracted/pLossFactorInternal.csv    same, re-based on the model years

The corridor mapping holds anchor years as columns. A value holds from its anchor until
the next one, so a corridor that comes into service in 2030 is written as 1e-09 at the
2026 anchor and its rating at the 2030 anchor. Nothing is interpolated: an
interconnection is commissioned, it does not fade in.

SEASONS ARE NEVER NAMED IN THE HAND-EDITED FILES. A corridor carries one 'all' line
applied to every season, and optionally an override written as a WINDOW OF MONTHS; a
contract carries its window of months too. Both are turned into season names here,
against whatever seasons_months.csv declares, so the season set can be re-cut without
a line of the mappings moving.

A corridor override has to be a whole number of seasons, checked below: half a season
would leave it undefined whether the rating applies to all of it or none. A contract
window may take part of a season, because the contracted equality of base.gms is
written on the season total: the season is flagged and carries only the share of the
volume that falls in the months of the window it holds, pro rata by days. The Rogun
contracts run April-September, which takes April out of the March-April season.

THE CONTRACTED EQUALITY PINS THE WHOLE FLOW OF THE LEG IN A FLAGGED SEASON (base.gms,
eContractedSeasonalTransfer), so every volume that crosses the leg has to be in
contract_volumes.csv, one component per contract. A component carries its own window,
equal to the window of the leg or 'all'. An 'all' component -- a contract that runs
every month -- puts its share by days in the flagged seasons, and its remainder,
the months outside the window where the leg has no flag, as a minimum flow in
pMinImport: the flat rate of the annual volume, in MW. The floor is written a little
under that rate so that the rounding of the seasonal shares never sets the two
constraints against each other, which the build checks. A volume holds past the last
year of its component and is zero before the first.

A leg flagged without any volume gets no energy record: the equality then reads zero
and holds the counter-flow shut over the window, as the 2020 model did.

THE HISTORICAL CAP CALIBRATES THE FIRST MODEL YEAR ON OBSERVED TRADE.
eHistoricalAnnualTransferLimit (base.gms) holds the annual flow of a flagged corridor
under pMaxAnnualTransfer in every year up to sHistoricalTradeLastYear, a pSettings
value set in build_casa.yaml. A flagged corridor without a value would be held at zero,
so the flag and the value are written from the same mapping and nothing else is
flagged. A cap is an upper bound only, and one above what the corridor can carry in
the first model year is refused, a unit slip being the likelier reading.

The 1e-09 convention comes from the 2020 model: the GAMS reader turns a plain 0 into
a missing record, so a closed corridor is written as a value small enough to be zero
and large enough to keep the record.
"""

import argparse
import csv
import io
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
YEAR_HOURS = 8760.0
FLOOR_MARGIN_MW = 0.05


def read_csv(path):
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        return next(rd), [r for r in rd if any(c.strip() for c in r)]


def write_csv(path, table):
    with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh, lineterminator="\n").writerows(table)


def months_of(text):
    text = str(text).strip()
    if text.lower() == "all":
        return list(range(1, 13))
    return [int(m) for m in text.split(",") if m.strip()]


def seasons(path):
    """[(season, months, days)] in file order, checked to cover the year exactly."""
    header, rows = read_csv(path)
    i = {name.strip(): j for j, name in enumerate(header)}
    out = []
    for r in rows:
        ms = months_of(r[i["months"]])
        out.append((r[i["season"]].strip(), ms, sum(MONTH_DAYS[m - 1] for m in ms)))
    covered = sorted(m for _, ms, _ in out for m in ms)
    if covered != list(range(1, 13)):
        raise ValueError("the seasons do not cover the twelve months exactly")
    return out


def overlap(months, season_set, what):
    """[(season, days of the window inside it, whole)] in season order."""
    want = set(months)
    out = []
    for name, ms, days in season_set:
        inside = want.intersection(ms)
        if inside:
            out.append((name, sum(MONTH_DAYS[m - 1] for m in inside), len(inside) == len(ms)))
    if not out:
        raise ValueError("{}: the window {} matches no season".format(what, sorted(want)))
    return out


def window(months, season_set, what):
    """The seasons a corridor window covers, which has to be whole seasons.

    Raised rather than guessed: a window that takes part of a season is a mismatch
    between a rating and the way the year was cut, and the model would carry it
    silently -- a rating applied to months it was never written for.
    """
    hit = overlap(months, season_set, what)
    partial = [name for name, _d, whole in hit if not whole]
    if partial:
        raise ValueError("{}: the window {} cuts season(s) {} in half. A corridor window "
                         "has to be a whole number of seasons; either move the season "
                         "boundaries in seasons_months.csv or the window here."
                         .format(what, sorted(set(months)), partial))
    return [name for name, _d, _w in hit]


def anchors(header):
    """Year columns of the mapping, in order."""
    out = []
    for i, name in enumerate(header):
        try:
            out.append((int(str(name).strip()), i))
        except ValueError:
            continue
    if not out:
        raise KeyError("no year column in the mapping (header: {})".format(header))
    return sorted(out)


def value_at(row, cols, year):
    """The anchor in force for that year: the last one at or before it."""
    take = cols[0]
    for y, i in cols:
        if y <= year:
            take = (y, i)
    return row[take[1]].strip()


def rebase(path, index_cols, years):
    """Re-emit a year-indexed resource on the model years, holding the last value.

    The inherited tables stop at 2030. A missing year is read as zero by GAMS, so a
    value would simply vanish after 2030; holding the last known value keeps it alive.
    """
    header, rows = read_csv(path)
    cols = anchors(header[index_cols:])
    cols = [(y, i + index_cols) for y, i in cols]
    out = [header[:index_cols] + [str(y) for y in years]]
    for r in rows:
        out.append(r[:index_cols] + [value_at(r, cols, y) for y in years])
    return out


def spread(total, weights):
    """Split an energy over seasons pro rata by weight (days).

    The contracted-transfer equality of base.gms sums the flows of one season and
    matches them to one cell, so a window that spans several seasons carries a SHARE
    of the volume in each. The residual of the rounding goes to the heaviest season
    so that the shares add back to the contracted total.
    """
    span = float(sum(weights))
    parts = [round(total * w / span, 3) for w in weights]
    k = weights.index(max(weights))
    parts[k] = round(parts[k] + total - sum(parts), 3)
    return parts


def number(value):
    """A value written back without the noise of the float that carried it."""
    return "{:g}".format(value)


def component_at(series, year):
    """(gwh, months) of a contract component in a model year.

    Zero before its first year; past its last year the last value holds, which
    assumes the contract is renewed and is said so in the mapping note.
    """
    known = sorted(series)
    if year < known[0]:
        return 0.0, series[known[0]][1]
    take = known[0]
    for y in known:
        if y <= year:
            take = y
    return series[take]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=os.path.join(REPO, "epm", "input", "data_casa"))
    ap.add_argument("--reference", default=os.path.join(REPO, "epm", "input", "data_casa_2020"))
    args = ap.parse_args()

    maps = os.path.join(HERE, "mappings")
    out_dir = os.path.join(HERE, "extracted")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    years = [int(r[0]) for r in read_csv(os.path.join(args.target, "y.csv"))[1] if r[0].strip()]
    season_set = seasons(os.path.join(maps, "seasons_months.csv"))
    season_names = [name for name, _ms, _d in season_set]
    season_days = dict((name, d) for name, _ms, d in season_set)

    # ---- transfer limits ---------------------------------------------------
    header, rows = read_csv(os.path.join(maps, "corridors.csv"))
    cols = anchors(header)

    base, override, order = {}, {}, []
    for r in rows:
        key = (r[0].strip(), r[1].strip())
        when = r[2].strip()
        if when.lower() == "all":
            if key in base:
                raise ValueError("corridor {} declared twice as 'all'".format(key))
            base[key] = r
            order.append(key)
        else:
            for season in window(months_of(when), season_set, "corridor {}".format(key)):
                if (key, season) in override:
                    raise ValueError("corridor {} overridden twice in {}".format(key, season))
                override[(key, season)] = r
    missing = {k for (k, _s) in override} - set(base)
    if missing:
        raise ValueError("season override without an 'all' line: {}".format(sorted(missing)))

    limits = [["From", "To", "q"] + [str(y) for y in years]]
    for key in order:
        for season in season_names:
            r = override.get((key, season), base[key])
            limits.append([key[0], key[1], season] + [value_at(r, cols, y) for y in years])
    write_csv(os.path.join(out_dir, "pTransferLimit.csv"), limits)

    # ---- contracted trade --------------------------------------------------
    _chead, crows = read_csv(os.path.join(maps, "contracts.csv"))
    legs = {}
    for r in crows:
        key = (r[0].strip(), r[1].strip())
        if key not in base:
            raise ValueError("contract {} is on no corridor of corridors.csv".format(key))
        if key in legs:
            raise ValueError("contract {} declared twice".format(key))
        legs[key] = months_of(r[2])

    vhead, vrows = read_csv(os.path.join(maps, "contract_volumes.csv"))
    vi = {name.strip(): j for j, name in enumerate(vhead)}
    components = {}
    for r in vrows:
        key = (r[vi["from"]].strip(), r[vi["to"]].strip())
        if key not in legs:
            raise ValueError("contract_volumes.csv carries {} but contracts.csv does not "
                             "declare the leg".format(key))
        series = components.setdefault(key, {}).setdefault(r[vi["component"]].strip(), {})
        y = int(r[vi["year"]])
        if y in series:
            raise ValueError("{} {}: year {} given twice".format(key, r[vi["component"]], y))
        series[y] = (float(r[vi["gwh"]] or 0), r[vi["months"]].strip())

    flags = [["zone1", "zone2", "q", "value"]]
    energy = [["zone1", "zone2", "q"] + [str(y) for y in years]]
    floors = [["zone1", "zone2"] + [str(y) for y in years]]
    contracted = 0
    for r in crows:
        key = (r[0].strip(), r[1].strip())
        hit = overlap(legs[key], season_set, "contract {}".format(key))
        flagged = [name for name, _d, _w in hit]
        for season in flagged:
            flags.append([key[0], key[1], season, 1])
        if key not in components:
            continue
        contracted += 1
        cells = {s: [0.0] * len(years) for s in flagged}
        floor = [0.0] * len(years)
        for comp, series in sorted(components[key].items()):
            for i, y in enumerate(years):
                gwh, when = component_at(series, y)
                if not gwh:
                    continue
                if when.lower() == "all":
                    # Every month: each flagged season takes its share of the year,
                    # the unflagged ones are held by the floor.
                    weights = [season_days[s] for s in flagged]
                    shares = [round(gwh * w / sum(MONTH_DAYS), 3) for w in weights]
                    floor[i] += gwh * 1e3 / YEAR_HOURS
                elif sorted(months_of(when)) == sorted(legs[key]):
                    shares = spread(gwh, [d for _n, d, _w in hit])
                else:
                    raise ValueError("{} {} {}: the window {} is neither the window of "
                                     "the leg {} nor 'all'".format(key, comp, y, when,
                                                                   legs[key]))
                for s, sh in zip(flagged, shares):
                    cells[s][i] += sh
        for season in flagged:
            energy.append([key[0], key[1], season] + [number(round(v, 3)) for v in cells[season]])
        if any(floor):
            written = [math.floor((f - FLOOR_MARGIN_MW) * 10) / 10 if f else 0.0 for f in floor]
            for season in flagged:
                hours = season_days[season] * 24
                for i, f in enumerate(written):
                    if f and f * hours > cells[season][i] * 1e3:
                        raise ValueError("{} {} {}: the floor of {} MW over {} h exceeds the "
                                         "contracted {} GWh".format(key, season, years[i], f,
                                                                    hours, cells[season][i]))
            floors.append([key[0], key[1]] + [number(f) if f else "0" for f in written])

    write_csv(os.path.join(out_dir, "pContractedTradeFlag.csv"), flags)
    write_csv(os.path.join(out_dir, "pContractedTradeEnergy.csv"), energy)
    write_csv(os.path.join(out_dir, "pMinImport.csv"), floors)

    # ---- historical annual caps --------------------------------------------
    _hhead, hrows = read_csv(os.path.join(maps, "historical_trade.csv"))
    hflags = [["zone1", "zone2", "value"]]
    caps = [["zone1", "zone2", "value"]]
    for r in hrows:
        key = (r[0].strip(), r[1].strip())
        if key not in base:
            raise ValueError("historical cap {} is on no corridor of corridors.csv".format(key))
        if any((c[0], c[1]) == key for c in caps[1:]):
            raise ValueError("historical cap {} declared twice".format(key))
        gwh = float(r[2])
        if gwh <= 0:
            raise ValueError("historical cap {}: {} GWh. A closed corridor is closed in "
                             "corridors.csv, not here".format(key, r[2]))
        # What the corridor can carry in the first model year, season by season.
        reach = sum(float(value_at(override.get((key, s), base[key]), cols, years[0]))
                    * season_days[s] * 24 / 1e3 for s in season_names)
        if gwh > reach:
            raise ValueError("historical cap {}: {} GWh, above the {:.0f} GWh the corridor "
                             "can carry in {}".format(key, r[2], reach, years[0]))
        hflags.append([key[0], key[1], 1])
        caps.append([key[0], key[1], number(gwh)])
    write_csv(os.path.join(out_dir, "pHistoricalTradeFlag.csv"), hflags)
    write_csv(os.path.join(out_dir, "pMaxAnnualTransfer.csv"), caps)

    # ---- candidate lines ---------------------------------------------------
    thead, trows = read_csv(os.path.join(maps, "transmission_candidates.csv"))
    ti = {name.strip(): j for j, name in enumerate(thead)}
    lines = [["From", "To", "EarliestEntry", "MaximumNumOfLines", "CapacityPerLine",
              "CostPerLine", "Life", "Status"]]
    seen_pairs = set()
    for r in trows:
        a, b = r[ti["from"]].strip(), r[ti["to"]].strip()
        pair = frozenset((a, b))
        if pair in seen_pairs:
            raise ValueError("candidate line {}-{} declared twice (the model reads a pair "
                             "in both directions)".format(a, b))
        seen_pairs.add(pair)
        if (a, b) not in base and (b, a) not in base:
            raise ValueError("candidate line {}-{} is on no corridor of corridors.csv"
                             .format(a, b))
        status = int(r[ti["status"]])
        if status not in (2, 3):
            raise ValueError("candidate line {}-{}: status {} is neither 2 (committed) nor "
                             "3 (candidate)".format(a, b, status))
        earliest = int(r[ti["earliest"]])
        if earliest not in years:
            raise ValueError("candidate line {}-{}: earliest year {} is not a model year"
                             .format(a, b, earliest))
        lines.append([a, b, earliest, int(r[ti["max_lines"]]), r[ti["mw_per_line"]].strip(),
                      r[ti["musd_per_line"]].strip(), r[ti["life"]].strip(), status])
    write_csv(os.path.join(out_dir, "pNewTransmission.csv"), lines)

    # ---- losses ------------------------------------------------------------
    # The 2020 table stops at 2030, and a missing year reads as zero: the November
    # runs carried lossless transmission from 2031. Every pair is re-based on the
    # model years at its last 2020 value, 0.005 on an open corridor and 1e-09 on a
    # closed leg, and losses.csv overrides the pairs it names.
    loss = rebase(os.path.join(args.reference, "trade", "pLossFactorInternal.csv"), 2, years)
    _lhead, lrows = read_csv(os.path.join(maps, "losses.csv"))
    loss_of = {(r[0].strip(), r[1].strip()): r[2].strip() for r in lrows}
    seen = set()
    for r in loss[1:]:
        key = (r[0].strip(), r[1].strip())
        seen.add(key)
        if key in loss_of:
            r[2:] = [loss_of[key]] * len(years)
    unknown = set(loss_of) - seen
    if unknown:
        raise ValueError("losses.csv names pairs the 2020 table does not carry: {}"
                         .format(sorted(unknown)))
    write_csv(os.path.join(out_dir, "pLossFactorInternal.csv"), loss)

    print("Seasons: {}".format(", ".join("{} ({} d)".format(n, d)
                                         for n, _m, d in season_set)))
    print("Corridors: {} directed, {} seasons, {} years {}-{}"
          .format(len(order), len(season_names), len(years), years[0], years[-1]))
    print("Season overrides: {}".format(len(override) or "none"))
    print("Contracts: {} legs flagged on {} rows, {} carrying a volume on {} rows, "
          "{} with an all-year floor".format(len(crows), len(flags) - 1, contracted,
                                            len(energy) - 1, len(floors) - 1))
    print("Historical caps: {} corridors, {} GWh in all, up to sHistoricalTradeLastYear"
          .format(len(caps) - 1, number(sum(float(c[2]) for c in caps[1:]))))
    print("Candidate lines: {}".format(len(lines) - 1))
    print("Losses: {} directed pairs on the model years, {} overridden by losses.csv"
          .format(len(loss) - 1, len(loss_of)))
    print("Written: pTransferLimit, pContractedTradeFlag, pContractedTradeEnergy, "
          "pMinImport, pHistoricalTradeFlag, pMaxAnnualTransfer, pNewTransmission, "
          "pLossFactorInternal")


if __name__ == "__main__":
    main()
