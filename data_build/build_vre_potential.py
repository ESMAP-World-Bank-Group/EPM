# -*- coding: utf-8 -*-
"""Hold the solar and wind candidates of a zone to the resource DeCA states for it.

Last pass of the fleet chain, after build_zone_cap.py and before build.py --apply. It
reads extracted/pGenDataInput.csv and writes it back, with a report in
extracted/vre_potential_report.csv.

WHY. build_fleet.py sets what a solar or wind candidate may build from the DeCA
connection rate (RenewableMaxEntry), and derives the cumulative cap, the Capacity column
that main.gms:754 reads as the most a candidate may ever build, from that rate over the
run. That is a speed limit, not a resource limit. DeCA also states the resource, per
oblast and per yield tier, in the RenewablePP sheet of the KG book and the Renewable PP
Candidates sheet of the TJ book, estimated with the REZoning tool. The v7 run built 5.8
GW of solar in southern Kyrgyzstan, where DeCA finds 2.8 GW, and the wind rows of
southern Tajikistan could build 13 GW where DeCA finds 219 MW.

HOW. mappings/vre_potential.csv maps each Area of a book (North, South) to a zone; every
Area of a mapped book has to be named, so none is dropped by accident. The resource of a
zone is the sum of Max Capacity over its oblasts and tiers, SPP read as PV/Solar and WPP
as WT/Wind. What already occupies it is the Status 1 and 2 rows of that zone and
technology still standing in the last model year, operating and committed alike, and the
room is the resource less that. Where the cumulative caps of the zone's Status 3 rows
(the generic entry and its post-2031 step row) add up to more than the room, each is
scaled down by the same factor: the yearly rates are left as they are, and the post-2031
row keeps its share of the room so the higher DeCA rate can still be used after 2031.
A zone whose room is nil gets caps of 0: the rows stay in the table and cannot build.

GRID HOSTING. mappings/vre_grid_hosting.csv may also hold a zone and technology to the
solar or wind its grid has been shown to carry, operating, committed and new together.
The resource is then read as the lesser of the two. Kyrgyzstan, since v10 (November
2026): the WB Kyrgyz VRE integration study, Task 4 (MRC, draft of December 2023), runs
its load flow and N-1 analyses to 2040 on one plan, the NESK connection conditions plus
Kongorchok, 1,100 MW of solar and 200 MW of wind, all in the north and all on line by
2028, and finds that plan feasible with the reinforcements it lists. Nothing beyond it
and nothing in the south is studied, so the north is held to it and the south to zero.

GRID COST. A row of the mapping may also carry grid_capex_musd_per_mw, a connection and
reinforcement cost added to the Capex of the zone's solar and wind candidates. For
Kyrgyzstan, since v10, it is the network programme of Task 5 of the same study (v1.2,
Table 11): 670 million USD over 2023-2040, less the 118.7 million USD of the Kambarata-1
500 kV connection, spread over the 1,300 MW of solar and wind Task 4 integrates, 0.42
million USD per MW. It is an upper bound, since demand growth drives part of that
programme; v8 and v9 carried 0.2, an assumption with no source. Two caveats. The adder rides on
pCapexTrajectoriesDefault, so it falls with the solar and wind cost curves where a grid
cost would not. And the pass must stay idempotent although it adds: the Capex it finds
has to be the one the 2020 reference table gives the zone's generic candidate (the
_2031 step row reads the same row), or that plus the adder when the pass has already
run, and any other value stops it, since it means an upstream pass now prices these
candidates and the adder has to be reconsidered against it.

Only Kyrgyzstan and Tajikistan are mapped, the scope decided for the v8 build. The KZ,
UZ and TM books carry the same sheet; mapping them is one line per Area.

No .gms file is touched and nothing is written to the deployed data folder: build.py
--apply copies the extracted tables.
"""
import argparse
import csv
import io
import os
import sys

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BOOK = "20250306_DeCA - AssumptionBook - {}_V5.1_Clean.xlsx"
SHEETS = ("RenewablePP", "Renewable PP Candidates")
TECH = {"SPP": ("PV", "Solar"), "WPP": ("WT", "Wind")}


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


def fnum(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def read_resource(path):
    """{(area, tech, fuel): MW} from the renewable candidates sheet of one book."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    names = [n for n in wb.sheetnames if n in SHEETS]
    if len(names) != 1:
        raise KeyError("expected one of {0} in {1}, found {2}".format(SHEETS, path, names))
    rows = list(wb[names[0]].iter_rows(values_only=True))
    head = None
    for i, row in enumerate(rows):
        cells = [str(v).strip() if v is not None else "" for v in row]
        if "Technology" in cells and "Area" in cells:
            head = i, cells
            break
    if head is None:
        raise KeyError("no header row in " + names[0] + " of " + path)
    i, cells = head
    cap = [k for k, c in enumerate(cells) if c.startswith("Max") and "Capacity" in c]
    if len(cap) != 1:
        raise KeyError("no single Max Capacity column in " + names[0] + " of " + path)
    c_cap, c_tech, c_area = cap[0], cells.index("Technology"), cells.index("Area")
    out = {}
    for row in rows[i + 1:]:
        tech = row[c_tech] if len(row) > c_tech else None
        if tech not in TECH:
            continue
        area = str(row[c_area]).strip()
        key = (area,) + TECH[tech]
        out[key] = out.get(key, 0.0) + float(row[c_cap] or 0.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", default=os.path.join(HERE, "mappings"))
    ap.add_argument("--extracted", default=os.path.join(HERE, "extracted"))
    ap.add_argument("--books", default=os.path.join(REPO, "..", "data_collection", "Mercados"))
    ap.add_argument("--target", default=os.path.join(REPO, "epm", "input", "data_casa"))
    ap.add_argument("--reference",
                    default=os.path.join(REPO, "epm", "input", "data_casa_2020"))
    args = ap.parse_args()
    _, yrows = read_csv(os.path.join(args.target, "y.csv"))
    horizon = max(int(r[0]) for r in yrows if r and r[0].strip())

    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    mh, maps = read_csv(os.path.join(args.maps, "vre_potential.csv"))
    mc = index(mh)
    zone_of, books, grid = {}, {}, {}
    for r in maps:
        book, area, z = r[mc["book"]].strip(), r[mc["area"]].strip(), r[mc["z"]].strip()
        if (book, area) in zone_of:
            raise ValueError("vre_potential.csv names {0} {1} twice".format(book, area))
        zone_of[(book, area)] = z
        books.setdefault(book, set()).add(area)
        add = fnum(r[mc["grid_capex_musd_per_mw"]]) if "grid_capex_musd_per_mw" in mc else 0.0
        if grid.get(z, add) != add:
            raise ValueError("two grid costs for " + z + " in vre_potential.csv")
        grid[z] = add

    hosting = {}
    hpath = os.path.join(args.maps, "vre_grid_hosting.csv")
    if os.path.exists(hpath):
        hh, hrows = read_csv(hpath)
        hc = index(hh)
        for r in hrows:
            key = (r[hc["z"]].strip(), r[hc["tech"]].strip(), r[hc["fuel"]].strip())
            if key in hosting:
                raise ValueError("vre_grid_hosting.csv names {0} twice".format(key))
            hosting[key] = float(r[hc["hosting_mw"]])

    rh, refs = read_csv(os.path.join(args.reference, "supply", "pGenDataInput.csv"))
    rc = index(rh)
    ref_capex = dict((r[rc["g"]].strip(), fnum(r[rc["Capex"]])) for r in refs)

    resource = {}
    for book in sorted(books):
        found = read_resource(os.path.join(args.books, BOOK.format(book)))
        areas = set(a for a, _, _ in found)
        if areas != books[book]:
            raise ValueError("the {0} book has Areas {1}, vre_potential.csv names {2}"
                             .format(book, sorted(areas), sorted(books[book])))
        for (area, tech, fuel), mw in found.items():
            key = (zone_of[(book, area)], tech, fuel)
            resource[key] = resource.get(key, 0.0) + mw

    gh, gens = read_csv(os.path.join(args.extracted, "pGenDataInput.csv"))
    gc = index(gh)

    def standing(r):
        retr = r[gc["RetrYr"]].strip()
        return not retr or fnum(retr) > horizon

    unknown = set(hosting) - set(resource)
    if unknown:
        raise KeyError("vre_grid_hosting.csv names pairs with no resource: {0}".format(sorted(unknown)))

    report = []
    for (z, tech, fuel), deca in sorted(resource.items()):
        grid_mw = hosting.get((z, tech, fuel))
        potential = deca if grid_mw is None else min(deca, grid_mw)
        same = [r for r in gens if r[gc["z"]] == z and r[gc["tech"]] == tech
                and r[gc["fuel"]] == fuel]
        installed = sum(fnum(r[gc["Capacity"]]) for r in same
                        if r[gc["Status"]].strip() in ("1", "2") and standing(r))
        cands = [r for r in same if r[gc["Status"]].strip() == "3"]
        if not cands:
            raise KeyError("no {0} {1} candidate in {2}".format(tech, fuel, z))
        before = sum(fnum(r[gc["Capacity"]]) for r in cands)
        room = max(0.0, potential - installed)
        factor = min(1.0, room / before) if before > 0 else 1.0
        if factor < 1.0:
            for r in cands:
                r[gc["Capacity"]] = "{0:.6g}".format(fnum(r[gc["Capacity"]]) * factor)
        after = sum(fnum(r[gc["Capacity"]]) for r in cands)

        add, capex = grid.get(z, 0.0), []
        for r in cands:
            g = r[gc["g"]].strip()
            generic = g[:-len("_2031")] if g.endswith("_2031") else g
            if generic not in ref_capex:
                raise KeyError("no 2020 reference row for " + generic)
            base, now = ref_capex[generic], fnum(r[gc["Capex"]])
            if abs(now - base) < 1e-9:
                r[gc["Capex"]] = "{0:.6g}".format(base + add)
            elif abs(now - (base + add)) > 1e-9:
                raise ValueError("{0} has Capex {1}, neither the 2020 {2} nor {2} plus the "
                                 "grid cost {3}: an upstream pass now prices it"
                                 .format(g, now, base, add))
            capex.append(fnum(r[gc["Capex"]]))

        report.append([z, tech, fuel, "{0:.1f}".format(deca),
                       "" if grid_mw is None else "{0:.1f}".format(grid_mw),
                       "{0:.1f}".format(installed), "{0:.1f}".format(room),
                       "{0:.1f}".format(before), "{0:.1f}".format(after),
                       "{0:.4f}".format(factor), "{0:g}".format(add),
                       "{0:g}".format(max(capex)), ";".join(r[gc["g"]] for r in cands)])
        out.write("{0} {1}: resource {2:.0f} MW{9}, installed {3:.0f}, room {4:.0f}; "
                  "candidate caps {5:.0f} -> {6:.0f} MW; capex {7:g} M$/MW (grid +{8:g})\n"
                  .format(z, tech, deca, installed, room, before, after,
                          max(capex), add,
                          "" if grid_mw is None else ", grid hosting {0:.0f}".format(grid_mw)))

    write_csv(os.path.join(args.extracted, "pGenDataInput.csv"), gh, gens)
    write_csv(os.path.join(args.extracted, "vre_potential_report.csv"),
              ["z", "tech", "fuel", "resource_mw", "grid_hosting_mw", "installed_mw", "room_mw",
               "candidate_cap_before_mw", "candidate_cap_after_mw", "factor",
               "grid_capex_musd_per_mw", "capex_musd_per_mw", "rows"],
              report)
    out.write("VRE potential: {0} zone-technology pairs, {1} held below their speed-"
              "derived cap\n".format(len(report),
                                     sum(1 for r in report if float(r[9]) < 1.0)))


if __name__ == "__main__":
    main()
