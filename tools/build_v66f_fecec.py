# -*- coding: utf-8 -*-
"""FreeExpCEC, "CEC and Turkish grid" (MB's go of 27 December 2026, relayed by session C, built by session D): free
expansion of the four CEC segments and the Turkish internal links only, on the proposed Turkish internal limits with
DIRECT imposed, with the central column and 44 sensitivities.

Central column
  Int_FreeExpCEC_v66f = Int_FreeExpTR_TRLimD_v66f (scenarios_v66f_fetrlimd.csv) with one row changed: pNewTransmission
  goes to trade/pNewTransmission_robg_freeexp_cec_v66_l35.csv, the FreeExpTR candidate file without the Black Sea
  cables and their hubs (Georgia-Romania, GEC_GE-Romania, AzerbaijanMain-GEC_AZ, GEC_AZ-GEC_GE, GEC_GE-Georgia) and
  without the Armenia-EastAna row (already closed: 0 lines at most). Kept: the four CEC segments (Georgia-EastAna;
  AzerbaijanMain-Nakhchivan with Nakhchivan-EastAna; the trunk EastAna-Trakia; the exit Trakia-Bulgaria), the 16
  Turkish internal links, and the two committed cost rows that every run carries, Base included (Georgia-Armenia, the
  CTN line of 2030, and CenterAna-Trakia, DIRECT, both at 0 MW and Status 2; their capacity is in the limits file).
  Limits: trade/pTransferLimit_robg_base_trlimd_hvdc_v66.csv (TRLimD), so DIRECT is imposed and never a candidate.
  Zone map and loss file stay those of FreeExpTR (the GEC hub zones exist but no line reaches them).

Sensitivities, Int_FreeExpCEC_<code>_v66f: the central column plus the rows that Int_Base_<code>_v66f changes against
Int_Base_v66f. Where such a row is the transfer limit file, a combined file is written: the TRLimD file with the rows
of the sensitivity's border changes (cells that differ from the central file) put in place. NoCTN (Armenia-Georgia),
T24 and Fixed (Romania-Bulgaria, Romania-Hungary) and TEIAS15R (Bulgaria-Trakia, EastAna-Georgia, EastAna-Nakhchivan,
the plan's interconnection less the corridor increments). The old NoCTN, T24 and Fixed files also hold the GEC hub
link rows at the capacities of the GECO case; those rows belong to the GECO case and are not carried.
Columns with their own rule:
  TodayLim   today's model limits: the central column on trade/pTransferLimit_robg_base_hvdc_v66.csv.
  TRLim      proposed limits with DIRECT a candidate: trade/pTransferLimit_robg_base_trlim_hvdc_v66.csv and the CEC
             candidate file with the DIRECT row of FreeExpTR_TRLim (4,000 MW, Status 3).
  TRCapex50  the 16 Turkish internal links at 50 % capex: the FreeExpTR TRCapex50 file without the rows taken out.
  Capex50/75/150  line capex: the CEC file with the rows that the FreeExp capex file changes (the CEC segments, as in
             every Line capex run) taken from that file; the Turkish internal links keep their cost.
  CBAM       the real levy files of Base (no cable into the EU in this case; the FreeExp files add the two cables).

New files only. Writes into the staging folder by default (nothing in the data folder, nothing for DVC or git);
--install copies the same files into epm/input/data_blacksea (an existing file must hold the same bytes).

    python -I -X utf8 tools/build_v66f_fecec.py [--stage <dir>] [--install]
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "epm" / "input" / "data_blacksea"
STAGE = ROOT.parent / "Data" / "v66f_build" / "staging_fecec"
OUT = "scenarios_v66f_fecec.csv"
SCEN_FILES = ["scenarios_v66f.csv", "scenarios_v66f_b.csv", "scenarios_v66f_c.csv", "scenarios_v66f_cbam.csv",
              "scenarios_v66f_teias15r.csv", "scenarios_v66f_trlimd.csv", "scenarios_v66f_fetrlimd.csv"]
TL_CENTRAL = "trade/pTransferLimit_robg_base_hvdc_v66.csv"
TL_TRLIMD = "trade/pTransferLimit_robg_base_trlimd_hvdc_v66.csv"
TL_TRLIM = "trade/pTransferLimit_robg_base_trlim_hvdc_v66.csv"
NT_TR = "trade/pNewTransmission_robg_freeexp_tr_v66_l35.csv"
NT_TR_DIRECT = "trade/pNewTransmission_robg_freeexp_tr_directcand_v66_l35.csv"
NT_TR_TRCAPEX50 = "trade/pNewTransmission_robg_freeexp_tr_trcapex50_v66_l35.csv"
NT_FE = "trade/pNewTransmission_robg_freeexp_v66_l35.csv"
NT_FE_CAPEX = {x: "trade/pNewTransmission_robg_freeexp_capex%d_v66_l35.csv" % x for x in (50, 75, 150)}
NT_CEC = "trade/pNewTransmission_robg_freeexp_cec_v66_l35.csv"
NT_CEC_DIRECT = "trade/pNewTransmission_robg_freeexp_cec_directcand_v66_l35.csv"
NT_CEC_TRCAPEX50 = "trade/pNewTransmission_robg_freeexp_cec_trcapex50_v66_l35.csv"
NT_CEC_CAPEX = {x: "trade/pNewTransmission_robg_freeexp_cec_capex%d_v66_l35.csv" % x for x in (50, 75, 150)}
NT_NONE_DIRECT = "trade/pNewTransmission_none_directcand_v66_l35.csv"
DROP = [("Georgia", "Romania"), ("GEC_GE", "Romania"), ("AzerbaijanMain", "GEC_AZ"), ("GEC_AZ", "GEC_GE"),
        ("GEC_GE", "Georgia"), ("Armenia", "EastAna")]
CEC_SEGMENTS = {("Georgia", "EastAna"), ("EastAna", "Trakia"), ("Trakia", "Bulgaria"), ("AzerbaijanMain", "Nakhchivan"),
                ("Nakhchivan", "EastAna")}
TRZ = {"Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"}
DIRECT = ("CenterAna", "Trakia")
CTN = ("Georgia", "Armenia")
HUBZ = {"GEC_AZ", "GEC_GE"}
# sensitivity code -> (its Base transfer limit file, the combined file written here)
TL_SENS = {"NoCTN": ("trade/pTransferLimit_robg_base_hvdc_noctn_v63.csv",
                     "trade/pTransferLimit_robg_base_trlimd_noctn_hvdc_v66.csv"),
           "T24": ("trade/pTransferLimit_robg_base_hvdc_v62.csv",
                   "trade/pTransferLimit_robg_base_trlimd_t24_hvdc_v66.csv"),
           "Fixed": ("trade/pTransferLimit_robg_base_fixed_hvdc_v63.csv",
                     "trade/pTransferLimit_robg_base_trlimd_fixed_hvdc_v66.csv"),
           "TEIAS15R": ("teias/pTransferLimit_robg_base_teias15r_hvdc_v66.csv",
                        "teias/pTransferLimit_robg_base_trlimd_teias15r_hvdc_v66.csv")}
GROUPS = [("Central", ["Central"]),
          ("Türkiye", ["TodayLim", "TRLim", "TRCarbon", "TRDemandHigh", "TRDemandLow", "TRPlanPace", "TEIAS", "TEIASN",
                       "TEIAS15R", "Sinop", "TRCapex50", "GasPlantsMarket"]),
          ("EU", ["EU26LEV", "EU26HEV", "EU24NT", "EU24DE", "EU24GA", "CBAM", "T24", "Fixed", "EUREPlan",
                  "EUNuclearDelay", "NoNukeEU", "EUDataCentres"]),
          ("Caucasus", ["GeorgiaPolicy", "CaucasusRESigned", "CauREHigh", "CauSolarHigh", "NoCTN", "RussiaOpen",
                        "NoNukeAM", "AMWind30"]),
          ("Prices and costs", ["WorldGasHigh", "WorldGasLow", "CaucasusGasNetback", "ArmeniaGasV61", "Capex50",
                                "Capex75", "Capex150"]),
          ("General", ["AllPlans", "DryYear", "DR4", "DaysP2", "DaysD1"])]
NET_ROWS = {"zcmap", "pLossFactorInternal", "pNewTransmission", "pTransferLimit"}


def stop(msg):
    raise SystemExit("build_v66f_fecec: %s; nothing written" % msg)


def name_of(code):
    return "Int_FreeExpCEC_v66f" if code == "Central" else "Int_FreeExpCEC_%s_v66f" % code


# ------------------------------------------------------------------------------------------------ files, line based
def lines_of(rel):
    raw = (DATA / rel).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        stop("%s starts with a BOM" % rel)
    text = raw.decode("utf-8")
    eol = "\r\n" if "\r\n" in text else "\n"
    parts = text.split(eol)
    end = parts[-1] == ""
    if end:
        parts = parts[:-1]
    if join(parts, eol, end) != raw:
        stop("%s does not read back byte for byte" % rel)
    return parts, eol, end


def join(parts, eol, end):
    return (eol.join(parts) + (eol if end else "")).encode("utf-8")


def pair(line):
    f = line.split(",")
    return f[0], f[1]


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def same_values(a, b):
    """Two csv lines with the same text or the same numbers cell by cell."""
    fa, fb = a.split(","), b.split(",")
    return len(fa) == len(fb) and all(x == y or (num(x) is not None and num(x) == num(y)) for x, y in zip(fa, fb))


# ---------------------------------------------------------------------------------------------- candidate line files
def candidate_files():
    files, log = {}, []
    parts, eol, end = lines_of(NT_TR)
    head = parts[0]
    if head.split(",") != ["From", "To", "EarliestEntry", "MaximumNumOfLines", "CapacityPerLine", "CostPerLine",
                           "Life", "Status"]:
        stop("%s header %s" % (NT_TR, head))
    keys = [pair(p) for p in parts[1:]]
    if len(set(keys)) != len(keys):
        stop("%s has a pair twice" % NT_TR)
    for d in DROP:
        if keys.count(d) != 1:
            stop("%s: %s-%s found %d times" % (NT_TR, d[0], d[1], keys.count(d)))
    cec = [head] + [p for p in parts[1:] if pair(p) not in DROP]
    # what is left: the CEC segments and the Turkish links as candidates, the two committed cost rows
    for p in cec[1:]:
        f = p.split(",")
        k = (f[0], f[1])
        if HUBZ & set(k) or "Romania" in k:
            stop("CEC file keeps %s" % p)
        if k in (DIRECT, CTN):
            if f[4] not in ("0", "0.0") or f[7] != "2":
                stop("CEC file: %s is not a committed 0 MW row" % p)
        elif k in CEC_SEGMENTS or set(k) <= TRZ:
            if f[7] != "3" or not num(f[3]) or not num(f[4]):
                stop("CEC file: %s is not an open candidate" % p)
        else:
            stop("CEC file keeps %s, neither a CEC segment nor a Turkish link" % p)
    tr_links = [pair(p) for p in cec[1:] if set(pair(p)) <= TRZ and pair(p) not in (DIRECT, ("EastAna", "Trakia"))]
    if {pair(p) for p in cec[1:]} & CEC_SEGMENTS != CEC_SEGMENTS or len(tr_links) != 16:
        stop("CEC file: %d CEC segments, %d Turkish links" % (len({pair(p) for p in cec[1:]} & CEC_SEGMENTS),
                                                             len(tr_links)))
    files[NT_CEC] = join(cec, eol, end)
    log.append("%s: %s without %s (%d rows: 5 CEC segment rows, 16 Turkish links, CTN and DIRECT committed rows)"
               % (NT_CEC, NT_TR, ", ".join("%s-%s" % d for d in DROP), len(cec) - 1))

    # DIRECT as a candidate: the DIRECT row of FreeExpTR_TRLim
    pd_, eol2, end2 = lines_of(NT_TR_DIRECT)
    diff = [(a, b) for a, b in zip(parts, pd_) if a != b]
    if (eol2, end2) != (eol, end) or len(pd_) != len(parts) or len(diff) != 1 or pair(diff[0][0]) != DIRECT:
        stop("%s differs from %s on more than the DIRECT row" % (NT_TR_DIRECT, NT_TR))
    direct_line = diff[0][1]
    f = direct_line.split(",")
    if f[7] != "3" or num(f[4]) != 4000.0:
        stop("DIRECT candidate row %s" % direct_line)
    cd = [direct_line if i and pair(p) == DIRECT else p for i, p in enumerate(cec)]
    if cd != [head] + [p for p in pd_[1:] if pair(p) not in DROP]:
        stop("the two constructions of the DIRECT candidate file differ")
    files[NT_CEC_DIRECT] = join(cd, eol, end)
    log.append("%s: the CEC file with the DIRECT row of %s (%s)" % (NT_CEC_DIRECT, NT_TR_DIRECT, direct_line))

    # Turkish links at 50 % capex
    pt, eol3, end3 = lines_of(NT_TR_TRCAPEX50)
    if (eol3, end3) != (eol, end) or [pair(p) for p in pt[1:]] != keys or pt[0] != head:
        stop("%s has other rows than %s" % (NT_TR_TRCAPEX50, NT_TR))
    tc = [head] + [p for p in pt[1:] if pair(p) not in DROP]
    changed = []
    for a, b in zip(cec[1:], tc[1:]):
        if a == b:
            continue
        fa, fb = a.split(","), b.split(",")
        if fa[:5] + fa[6:] != fb[:5] + fb[6:] or abs(float(fb[5]) - 0.5 * float(fa[5])) > 1e-9:
            stop("TRCapex50: %s -> %s is not a cost at 50 %%" % (a, b))
        changed.append(pair(a))
    if sorted(changed) != sorted(tr_links):
        stop("TRCapex50 changes %s, not the 16 Turkish links" % changed)
    files[NT_CEC_TRCAPEX50] = join(tc, eol, end)
    log.append("%s: %s without the same rows; against the CEC file, the cost of the 16 Turkish links at 50 %%"
               % (NT_CEC_TRCAPEX50, NT_TR_TRCAPEX50))

    # line capex: rows the FreeExp capex file changes, taken from it
    pf, eolf, endf = lines_of(NT_FE)
    fe = {pair(p): p for p in pf[1:]}
    for x, rel in NT_FE_CAPEX.items():
        px, eolx, endx = lines_of(rel)
        if px[0] != pf[0] or [pair(p) for p in px[1:]] != [pair(p) for p in pf[1:]]:
            stop("%s has other rows than %s" % (rel, NT_FE))
        scaled = {pair(p): p for p in px[1:] if p != fe[pair(p)]}
        kept = {pair(p) for p in cec[1:]} & set(scaled)
        for k, line in scaled.items():
            a, b = fe[k].split(","), line.split(",")
            # the capex files write a cost with one decimal (25 x 0.75 -> 18.8); the CEC segment rows must be exact
            tol = 1e-9 if k in kept else 0.05 + 1e-9
            if a[:5] + a[6:] != b[:5] + b[6:] or abs(float(b[5]) - x / 100.0 * float(a[5])) > tol:
                stop("%s: %s -> %s is not a cost at %d %%" % (rel, fe[k], line, x))
        if kept != CEC_SEGMENTS:
            stop("%s scales %s among the CEC rows, not the five CEC segment rows" % (rel, sorted(kept)))
        for k in kept:
            if fe[k] != next(p for p in cec[1:] if pair(p) == k):
                stop("CEC segment %s differs between %s and %s" % (k, NT_FE, NT_TR))
        cx = [head] + [scaled[pair(p)] if pair(p) in kept else p for p in cec[1:]]
        files[NT_CEC_CAPEX[x]] = join(cx, eol, end)
        log.append("%s: the CEC file with the five CEC segment rows of %s (cost at %d %%); Turkish links unchanged"
                   % (NT_CEC_CAPEX[x], rel, x))
    return files, log


# ----------------------------------------------------------------------------------------------- transfer limit files
def keyed(rel):
    parts, eol, end = lines_of(rel)
    d = {}
    for p in parts[1:]:
        k = tuple(p.split(",")[:3])
        if k in d:
            stop("%s: key %s twice" % (rel, k))
        d[k] = p
    return parts, d, eol, end


def limit_files():
    files, log = {}, []
    pc, dc, eolc, endc = keyed(TL_CENTRAL)
    pdd, dd, eold, endd = keyed(TL_TRLIMD)
    if pc[0] != pdd[0] or list(dc) != list(dd) or (eolc, endc) != (eold, endd):
        stop("%s and %s differ in header, keys or line ends" % (TL_CENTRAL, TL_TRLIMD))
    trl = {k for k in dc if not same_values(dc[k], dd[k])}
    trl_pairs = {tuple(sorted(k[:2])) for k in trl}
    if len(trl_pairs) != 8 or tuple(sorted(DIRECT)) in trl_pairs:
        stop("TRLimD differs from the central file on %d pairs" % len(trl_pairs))
    yi = pc[0].split(",").index("2032")
    for k in dd:
        if k[:2] in (DIRECT, DIRECT[::-1]) and num(dd[k].split(",")[yi]) != 4000.0:
            stop("DIRECT in 2032 is not 4,000 MW in %s" % TL_TRLIMD)
    for code, (src, new) in TL_SENS.items():
        ps, ds, eols, ends = keyed(src)
        if ps[0] != pc[0]:
            stop("%s header differs" % src)
        only_c = [k for k in dc if k not in ds]
        only_s = [k for k in ds if k not in dc]
        if only_c:
            stop("%s lacks %d keys of the central file" % (src, len(only_c)))
        if any(not (HUBZ & set(k[:2])) for k in only_s):
            stop("%s has keys outside the central file that are not GEC hub rows: %s" % (src, only_s))
        changed = [k for k in dc if not same_values(dc[k], ds[k])]
        if not changed:
            stop("%s does not differ from the central file" % src)
        if set(changed) & trl:
            stop("%s changes rows that the proposed limits change: %s" % (src, sorted(set(changed) & trl)))
        out = [pdd[0]] + [ds[tuple(p.split(",")[:3])] if tuple(p.split(",")[:3]) in changed else p for p in pdd[1:]]
        # checks: against TRLimD only the sensitivity rows, against the sensitivity file only the proposed limit rows
        do = {tuple(p.split(",")[:3]): p for p in out[1:]}
        vs_d = sorted(k for k in dd if not same_values(do[k], dd[k]))
        vs_s = sorted(k for k in dc if not same_values(do[k], ds[k]))
        if vs_d != sorted(changed) or set(vs_s) != trl:
            stop("%s: the combined file does not check (%d, %d rows)" % (new, len(vs_d), len(vs_s)))
        files[new] = join(out, eold, endd)
        pairs = sorted({"%s-%s" % tuple(sorted(k[:2])) for k in changed})
        log.append("%s (%s): %s with the %d rows of %s that differ from the central file (%s)%s"
                   % (new, code, TL_TRLIMD, len(changed), src, ", ".join(pairs),
                      "; %d GEC hub rows of the old file not carried" % len(only_s) if only_s else ""))
    return files, log


# ---------------------------------------------------------------------------------------------------------- columns
def scenario(fname):
    with open(DATA / fname, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    cols = {head[j]: {r[0]: (r[j] if j < len(r) else "") for r in rows[1:]} for j in range(1, len(head))}
    return head[0], cols, [r[0] for r in rows[1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=str(STAGE))
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()

    cols, order, head0 = {}, [], None
    for f in SCEN_FILES:
        h, c, rows = scenario(f)
        head0 = head0 or h
        for r in rows:
            if r not in order:
                order.append(r)
        for n, v in c.items():
            if n in cols and any(cols[n].get(r, "") != v.get(r, "") for r in set(cols[n]) | set(v)):
                stop("%s twice with other content" % n)
            cols.setdefault(n, v)
    for f in sorted(DATA.glob("scenarios_v66f*.csv")):
        if f.name == OUT:  # an earlier install of this file: checked byte for byte below
            continue
        taken = [n for n in scenario(f.name)[1] if n.startswith("Int_FreeExpCEC")]
        if taken:
            stop("columns %s exist already in %s" % (taken, f.name))

    def get(n):
        if n not in cols:
            stop("%s not found" % n)
        return {r: cols[n].get(r, "") for r in order}

    def diff(x, y):
        return [r for r in order if x[r] != y[r]]

    files, log = candidate_files()
    f2, l2 = limit_files()
    files.update(f2)
    log += l2

    base = get("Int_Base_v66f")
    tr_d = get("Int_FreeExpTR_TRLimD_v66f")
    if set(diff(tr_d, base)) != NET_ROWS or tr_d["pNewTransmission"] != NT_TR or tr_d["pTransferLimit"] != TL_TRLIMD:
        stop("Int_FreeExpTR_TRLimD_v66f differs from Int_Base_v66f on %s" % diff(tr_d, base))
    central = dict(tr_d)
    central["pNewTransmission"] = NT_CEC

    out, report = {}, []
    for group, codes in GROUPS:
        for code in codes:
            name = name_of(code)
            col = dict(central)
            parent = None  # the Base sensitivity column whose rows are added
            if code == "Central":
                pass
            elif code == "TodayLim":
                col["pTransferLimit"] = TL_CENTRAL
            elif code == "TRLim":
                parent = get("Int_Base_TRLim_v66f")
                if parent["pTransferLimit"] != TL_TRLIM or parent["pNewTransmission"] != NT_NONE_DIRECT:
                    stop("Int_Base_TRLim_v66f reads %s and %s" % (parent["pTransferLimit"], parent["pNewTransmission"]))
                col["pTransferLimit"], col["pNewTransmission"] = TL_TRLIM, NT_CEC_DIRECT
            elif code == "TRCapex50":
                t = get("Int_FreeExpTR_TRCapex50_v66f")
                if diff(t, get("Int_FreeExpTR_v66f")) != ["pNewTransmission"] or t["pNewTransmission"] != NT_TR_TRCAPEX50:
                    stop("Int_FreeExpTR_TRCapex50_v66f is not FreeExpTR with the TRCapex50 file")
                col["pNewTransmission"] = NT_CEC_TRCAPEX50
            elif code.startswith("Capex"):
                x = int(code[5:])
                t = get("Int_FreeExp_%s_v66f" % code)
                if diff(t, get("Int_FreeExp_v66f")) != ["pNewTransmission"] or t["pNewTransmission"] != NT_FE_CAPEX[x]:
                    stop("Int_FreeExp_%s_v66f is not FreeExp with %s" % (code, NT_FE_CAPEX[x]))
                col["pNewTransmission"] = NT_CEC_CAPEX[x]
            else:
                parent = get("Int_Base_%s_v66f" % code)
                rows = diff(parent, base)
                if not rows:
                    stop("Int_Base_%s_v66f does not differ from Int_Base_v66f" % code)
                for r in rows:
                    if r == "pTransferLimit":
                        if code not in TL_SENS or parent[r] != TL_SENS[code][0]:
                            stop("Int_Base_%s_v66f reads %s, no combined file for it" % (code, parent[r]))
                        col[r] = TL_SENS[code][1]
                    elif r in NET_ROWS:
                        stop("Int_Base_%s_v66f changes %s" % (code, r))
                    else:
                        col[r] = parent[r]
            # checks: against the central column, against the Base sensitivity, against the FreeExp runs that exist
            vs_c = diff(col, central)
            if parent is not None:
                vs_p = diff(col, parent)
                want = {"zcmap", "pLossFactorInternal", "pNewTransmission"} | (
                    {"pTransferLimit"} if col["pTransferLimit"] != parent["pTransferLimit"] else set())
                if set(vs_p) != want:
                    stop("%s differs from Int_Base_%s_v66f on %s" % (name, code, vs_p))
                if code != "TRLim" and set(vs_c) != set(diff(parent, base)):
                    stop("%s differs from the central column on %s" % (name, vs_c))
            twins = {"Central": "Int_FreeExpTR_TRLimD_v66f", "TodayLim": "Int_FreeExpTR_v66f",
                     "TRLim": "Int_FreeExpTR_TRLim_v66f"}
            twin = twins.get(code) or ("Int_FreeExpTR_TRLimD%s_v66f" % code if "Int_FreeExpTR_TRLimD%s_v66f" % code
                                       in cols else None)
            if twin and diff(col, get(twin)) != ["pNewTransmission"]:
                stop("%s differs from %s on %s" % (name, twin, diff(col, get(twin))))
            fe = "Int_FreeExp_%s_v66f" % code
            fe_diff = None
            if fe in cols:
                fe_diff = diff(col, get(fe))
                allowed = {"pNewTransmission", "pTransferLimit", "pCBAMLevy", "pCBAMLevyExt"}
                if not set(fe_diff) <= allowed:
                    stop("%s differs from %s on %s" % (name, fe, fe_diff))
            missing = sorted(v for v in col.values() if v.endswith((".csv", ".opt")) and not (DATA / v).exists()
                             and v not in files)
            if missing:
                stop("%s names files that are neither in the data folder nor written here: %s" % (name, missing))
            out[name] = col
            report.append("%-40s %-16s vs central: %s%s%s" % (
                name, group, ", ".join("%s=%s" % (r, col[r]) for r in vs_c) or "-",
                "; vs %s: only pNewTransmission" % twin if twin else "",
                "; vs %s: %s" % (fe, ", ".join(fe_diff)) if fe_diff is not None else ""))

    names = list(out)
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow([head0] + names)
    for r in order:
        w.writerow([r] + [out[n][r] for n in names])
    files[OUT] = s.getvalue().encode("utf-8")

    for line in log:
        print("  " + line)
    for line in report:
        print(line)

    root = DATA if a.install else Path(a.stage) / "data_blacksea"
    for rel, data in files.items():
        p = DATA / rel
        if p.exists() and p.read_bytes() != data:
            stop("%s exists in the data folder with another content" % rel)
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.read_bytes() == data:
            print("same content, left as is: %s" % p)
            continue
        if p.exists():
            stop("%s exists with another content" % p)
        p.write_bytes(data)
        print("wrote %s (%d bytes)" % (p, len(data)))
    # read back the scenario file
    with open(root / OUT, encoding="utf-8-sig", newline="") as fh:
        back = list(csv.reader(fh))
    if back[0][1:] != names or [r[0] for r in back[1:]] != order or any(
            back[i + 1][j + 1] != out[n][r] for i, r in enumerate(order) for j, n in enumerate(names)):
        raise SystemExit("build_v66f_fecec: read back of %s failed" % (root / OUT))
    print("%s: %d columns, %d rows (%s)" % (OUT, len(names), len(order), "installed" if a.install else "staged"))


if __name__ == "__main__":
    main()
