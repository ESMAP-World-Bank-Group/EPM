# -*- coding: utf-8 -*-
"""TRLimD: the Turkish internal limits of TRLim (session B's table v2, measured on the 2026 hourly flows) with DIRECT
imposed as in every other v6.6 run (CenterAna <-> Trakia, 4,000 MW each way from 2032), on Base, BSSC, GECO and
Onland2R. MB's go of 27 December 2026 ("oui"), to separate the effect of the tighter limits from the effect of DIRECT
becoming a candidate in TRLim.

New files only, in the data folder (an existing file is never overwritten):
  trade/pTransferLimit_robg_{base,bssc,geco,onland2r}_trlimd_hvdc_v66.csv
      = the TRLim file of the project, with the eight DIRECT rows of the central file of the same project put back at
        their place (central row order, TRLim values elsewhere).
  scenarios_v66f_trlimd.csv
      = the four TRLim columns of scenarios_v66f_c.csv, renamed Int_<project>_TRLimD_v66f, with pTransferLimit set to
        the new file and pNewTransmission set back to the central file (no DIRECT candidate).
Every new file is checked against both parents, cell by cell; every new column against both parent columns, row by row.

    python -I -X utf8 tools/build_v66f_trlimd.py [--data <data folder>]
"""
import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "epm" / "input" / "data_blacksea"
if "--data" in sys.argv:
    DATA = Path(sys.argv[sys.argv.index("--data") + 1])
PROJECTS = ["Base", "BSSC", "GECO", "Onland2R"]
DIRECT = {("CenterAna", "Trakia"), ("Trakia", "CenterAna")}


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def write_csv(p, header, rows):
    if p.exists():
        raise SystemExit("refused: %s exists" % p)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def column(path, name):
    header, rows = read_csv(path)
    j = header.index(name)
    return {r[0]: (r[j] if j < len(r) else "") for r in rows}, [r[0] for r in rows]


central = {p: column(DATA / "scenarios_v66f.csv", "Int_%s_v66f" % p)[0] for p in PROJECTS}
trlim, order = {}, None
for p in PROJECTS:
    trlim[p], order = column(DATA / "scenarios_v66f_c.csv", "Int_%s_TRLim_v66f" % p)

new_cols = {}
for p in PROJECTS:
    cen_f, trl_f = central[p]["pTransferLimit"], trlim[p]["pTransferLimit"]
    out_f = trl_f.replace("_trlim_hvdc_v66.csv", "_trlimd_hvdc_v66.csv")
    if out_f == trl_f:
        raise SystemExit("%s: unexpected TRLim file name %s" % (p, trl_f))
    h1, cen = read_csv(DATA / cen_f)
    h2, trl = read_csv(DATA / trl_f)
    if h1 != h2:
        raise SystemExit("%s: headers differ between %s and %s" % (p, cen_f, trl_f))
    key = lambda r: (r[0], r[1], r[2])  # noqa: E731
    cen_d = [r for r in cen if (r[0], r[1]) in DIRECT]
    if len(cen_d) != 8 or any((r[0], r[1]) in DIRECT for r in trl):
        raise SystemExit("%s: DIRECT rows: %d in the central file, %d in the TRLim file"
                         % (p, len(cen_d), sum((r[0], r[1]) in DIRECT for r in trl)))
    tmap = {key(r): r for r in trl}
    if [key(r) for r in cen if (r[0], r[1]) not in DIRECT] != [key(r) for r in trl]:
        raise SystemExit("%s: the TRLim file is not the central file without DIRECT (row keys or order)" % p)
    out = [r if (r[0], r[1]) in DIRECT else tmap[key(r)] for r in cen]
    # checks: against the central file only the TRLim pairs differ; against the TRLim file only DIRECT is added
    changed = sorted({(r[0], r[1]) for r, c in zip(out, cen) if r != c})
    added = [r for r in out if (r[0], r[1]) in DIRECT]
    if [r for r in out if (r[0], r[1]) not in DIRECT] != trl or added != cen_d:
        raise SystemExit("%s: check failed" % p)
    write_csv(DATA / out_f, h1, out)
    print("%-8s %s: %d rows = %s (%d rows) + DIRECT 8 rows of %s; %d directed pairs differ from the central file: %s"
          % (p, out_f, len(out), trl_f, len(trl), cen_f, len(changed), ", ".join("%s>%s" % c for c in changed)))
    d = dict(trlim[p])
    d["pTransferLimit"] = out_f
    d["pNewTransmission"] = central[p]["pNewTransmission"]
    new_cols["Int_%s_TRLimD_v66f" % p] = d
    diff_t = [k for k in order if d.get(k, "") != trlim[p].get(k, "")]
    diff_c = [k for k in order if d.get(k, "") != central[p].get(k, "")]
    print("         column Int_%s_TRLimD_v66f: rows changed from TRLim %s; differs from the central column in %s"
          % (p, diff_t, diff_c))
    if diff_t != ["pNewTransmission", "pTransferLimit"] or diff_c != ["pTransferLimit"]:
        raise SystemExit("%s: column check failed" % p)

header = ["paramNames"] + list(new_cols)
write_csv(DATA / "scenarios_v66f_trlimd.csv", header, [[k] + [new_cols[c].get(k, "") for c in new_cols] for k in order])
print("written", DATA / "scenarios_v66f_trlimd.csv", "with", len(new_cols), "columns")
