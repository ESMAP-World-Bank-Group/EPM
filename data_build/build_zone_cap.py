# -*- coding: utf-8 -*-
"""Cap what a group of zones may build each year, all technologies together.

Seventh pass of the fleet chain, after build_operating_dispatchable.py and before
build.py --apply. It reads extracted/pGenDataInput.csv and writes it back, with a
report in extracted/zone_build_cap_report.csv.

WHY. EPM has one build limit, pGenData(g,"BuildLimitperYear"), applied per plant and
per model year (main.gms:761, times the year weight), and no zonal or national cap.
The v4 run of the November 2026 rebuild let Afghanistan add 15 GW in the five NEPS
zones by 2050, from 1 GW, because its 33 candidates carried per-plant limits of 100 to
400 MW a year each and the named hydro projects ten million. A system that added half
a gigawatt in twenty years cannot deliver that, so a deliverability cap is written on
the zones together: a yearly rate for the group, shared across its zones and its
technologies, and carried by the per-plant column, which is the only one EPM reads.

HOW. mappings/zone_build_caps.csv names the group, its zones, the first year of the cap,
the rate, and a later year where the rate steps up. mappings/zone_build_cap_shares.csv
splits the rate across technology families (tech, fuel). The zone's share of the group
rate is its share of the group's 2026 demand (extracted/pDemandForecast.csv). Within a
zone, the family rate is split across the Status 3 rows of that family in proportion
to their size: a named project by its Capacity, the generic menu entry (the row ending
in _cand) by what the family rate could deliver over the run, the same room()
convention as build_fleet.py. A family named in the shares but absent from a zone gives
its share to the families the zone does have. A Status 3 row of a family without a
share gets a limit of 0: it stays in the table and cannot be built.

THE STEP. BuildLimitperYear cannot change over time, so the increment from the step
year is carried by a second menu entry per generic row, named <g>_<step year> with
StYr at the step year, exactly as build_fleet.py carries the DeCA post-2030 rates.
Named projects cannot be duplicated without counting them twice, so the increment is
shared across the generic families only. Each new row copies the availability row of
its parent in extracted/pAvailabilityCustom.csv.

No .gms file is touched and nothing is written to the deployed data folder: build.py
--apply copies the extracted tables.
"""
import argparse
import csv
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GENERIC = "_cand"


def read_csv(path):
    with io.open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def write_csv(path, header, rows):
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def index(header):
    return {h.strip(): i for i, h in enumerate(header)}


def room(rate, first, last):
    """A cumulative cap wide enough that the yearly rate is what binds (build_fleet.py)."""
    return rate * (last - first + 1)


def fnum(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", default=os.path.join(HERE, "mappings"))
    ap.add_argument("--extracted", default=os.path.join(HERE, "extracted"))
    ap.add_argument("--target", default=os.path.join(REPO, "epm", "input", "data_casa"))
    ap.add_argument("--horizon", type=int, default=None,
                    help="last model year; default the last year of <target>/y.csv")
    args = ap.parse_args()
    if args.horizon is None:
        _, yrows = read_csv(os.path.join(args.target, "y.csv"))
        args.horizon = max(int(r[0]) for r in yrows if r and r[0].strip())

    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    ch, caps = read_csv(os.path.join(args.maps, "zone_build_caps.csv"))
    cc = index(ch)
    sh, shares = read_csv(os.path.join(args.maps, "zone_build_cap_shares.csv"))
    sc = index(sh)
    gh, gens = read_csv(os.path.join(args.extracted, "pGenDataInput.csv"))
    gc = index(gh)
    ah, avail = read_csv(os.path.join(args.extracted, "pAvailabilityCustom.csv"))
    ac = index(ah)
    dh, demand = read_csv(os.path.join(args.extracted, "pDemandForecast.csv"))
    dc = index(dh)

    names = set(r[gc["g"]] for r in gens)
    avail_of = {r[ac["g"]]: r for r in avail}
    report = []
    added = []

    for cap in caps:
        group = cap[cc["group"]].strip()
        zones = [z.strip() for z in cap[cc["zones"]].split(";") if z.strip()]
        first = int(cap[cc["from_year"]])
        rate = float(cap[cc["cap_mw_per_year"]])
        step_year = int(cap[cc["step_year"]]) if cap[cc["step_year"]].strip() else None
        step_rate = float(cap[cc["step_cap_mw_per_year"]]) if step_year else rate
        weight_key = (cap[cc["weight"]].strip() or "demand_2026")
        if weight_key != "demand_2026":
            raise ValueError("zone_build_caps.csv: weight must be demand_2026, not " + weight_key)

        fam = {}
        for s in shares:
            if s[sc["group"]].strip() == group:
                fam[(s[sc["tech"]].strip(), s[sc["fuel"]].strip())] = float(s[sc["share"]])
        if abs(sum(fam.values()) - 1.0) > 1e-6:
            raise ValueError("zone_build_cap_shares.csv: the shares of {0} sum to {1:.4f}, not 1"
                             .format(group, sum(fam.values())))

        energy = {}
        for r in demand:
            if r[dc["type"]].strip() == "Energy" and r[dc["z"]].strip() in zones:
                energy[r[dc["z"]].strip()] = fnum(r[dc["2026"]])
        missing = [z for z in zones if z not in energy]
        if missing:
            raise KeyError("no 2026 demand for " + ", ".join(missing))
        total = sum(energy.values())

        out.write("## {0}: {1:g} MW a year from {2}".format(group, rate, first))
        if step_year:
            out.write(", {0:g} MW a year from {1}".format(step_rate, step_year))
        out.write(", {0} zones\n".format(len(zones)))

        for z in zones:
            w = energy[z] / total
            zrate = rate * w
            rows = [r for r in gens if r[gc["z"]].strip() == z and r[gc["Status"]].strip() == "3"
                    and not r[gc["g"]].startswith(z + "_BESS")]
            by_fam = {}
            for r in rows:
                by_fam.setdefault((r[gc["tech"]].strip(), r[gc["fuel"]].strip()), []).append(r)
            present = {k: v for k, v in fam.items() if k in by_fam}
            if not present:
                raise ValueError("{0} has no candidate of any family in the shares".format(z))
            norm = sum(present.values())

            for key, frows in sorted(by_fam.items()):
                if key not in present:
                    for r in frows:
                        was = r[gc["BuildLimitperYear"]]
                        r[gc["BuildLimitperYear"]] = "0"
                        report.append([r[gc["g"]], z, key[0], key[1], r[gc["StYr"]], r[gc["Capacity"]],
                                       was, "0", "no share of the {0} cap for {1}/{2}: cannot be built"
                                       .format(group, key[0], key[1])])
                    continue
                frate = zrate * present[key] / norm
                weights = {}
                for r in frows:
                    g = r[gc["g"]]
                    if g.endswith(GENERIC):
                        weights[g] = room(frate, max(first, int(r[gc["StYr"]])), args.horizon)
                    else:
                        weights[g] = fnum(r[gc["Capacity"]])
                wsum = sum(weights.values()) or 1.0
                for r in frows:
                    g = r[gc["g"]]
                    own = frate * weights[g] / wsum
                    was = r[gc["BuildLimitperYear"]]
                    r[gc["BuildLimitperYear"]] = "{0:.6g}".format(own)
                    why = ("{0} cap {1:g} MW/yr; {2} carries {3:.1%} of the group's 2026 demand, {4:.6g} MW/yr; "
                           "{5}/{6} share {7:.0%} of it, {8:.6g} MW/yr"
                           .format(group, rate, z, w, zrate, key[0], key[1], present[key] / norm, frate))
                    if g.endswith(GENERIC):
                        r[gc["Capacity"]] = "{0:.6g}".format(room(own, max(first, int(r[gc["StYr"]])), args.horizon))
                        why += ("; the menu entry takes {0:.0%} of the family rate against the named projects, "
                                "cumulative cap set to what the rate delivers to {1}"
                                .format(weights[g] / wsum, args.horizon))
                    else:
                        why += "; named project, {0:.0%} of the family rate by size".format(weights[g] / wsum)
                    report.append([g, z, key[0], key[1], r[gc["StYr"]], r[gc["Capacity"]], was,
                                   r[gc["BuildLimitperYear"]], why])

            if step_year and step_rate > rate:
                inc = (step_rate - rate) * w
                generic = {k: v for k, v in present.items()
                           if any(r[gc["g"]].endswith(GENERIC) for r in by_fam[k])}
                gnorm = sum(generic.values())
                for key, s in sorted(generic.items()):
                    parent = [r for r in by_fam[key] if r[gc["g"]].endswith(GENERIC)][0]
                    own = inc * s / gnorm
                    new = list(parent)
                    name = "{0}_{1}".format(parent[gc["g"]], step_year)
                    if name in names:
                        raise KeyError(name + " already exists")
                    names.add(name)
                    new[gc["g"]] = name
                    new[gc["StYr"]] = str(step_year)
                    new[gc["BuildLimitperYear"]] = "{0:.6g}".format(own)
                    new[gc["Capacity"]] = "{0:.6g}".format(room(own, step_year, args.horizon))
                    added.append(new)
                    if parent[gc["g"]] in avail_of:
                        a = list(avail_of[parent[gc["g"]]])
                        a[ac["g"]] = name
                        avail.append(a)
                    report.append([name, z, key[0], key[1], str(step_year), new[gc["Capacity"]], "",
                                   new[gc["BuildLimitperYear"]],
                                   "the {0} cap rises to {1:g} MW/yr in {2}; EPM has one column and cannot step, "
                                   "so this second menu entry carries the increment, {3:.6g} MW/yr for the zone, "
                                   "shared across the generic families only ({4:.0%} to {5}/{6})"
                                   .format(group, step_rate, step_year, inc, s / gnorm, key[0], key[1])])
            out.write("{0:<11} {1:5.1%} of demand: {2:7.2f} MW/yr, {3} rows capped"
                      .format(z, w, zrate, len(rows)))
            if step_year:
                out.write(", +{0:.2f} MW/yr from {1}".format((step_rate - rate) * w, step_year))
            out.write("\n")

    gens.extend(added)
    write_csv(os.path.join(args.extracted, "pGenDataInput.csv"), gh, gens)
    write_csv(os.path.join(args.extracted, "pAvailabilityCustom.csv"), ah, avail)
    write_csv(os.path.join(args.extracted, "zone_build_cap_report.csv"),
              ["g", "z", "tech", "fuel", "StYr", "Capacity", "limit_before", "limit_after", "why"], report)
    capped = [r for r in report if r[6] != ""]
    out.write("rows        {0} capped, {1} of them to 0, {2} step rows added; pGenDataInput now {3} units\n"
              .format(len(capped), sum(1 for r in capped if r[7] == "0"), len(added), len(gens)))
    out.write("report      extracted/zone_build_cap_report.csv\n")


if __name__ == "__main__":
    main()
