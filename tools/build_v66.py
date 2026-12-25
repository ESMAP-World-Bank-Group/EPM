"""v6.6 builder: the rerun table of 24 December 2026 applied to the v6.5 Int inputs, new files only.

Columns written to scenarios_v66.csv:
  Int_Base_v66b1 .. Int_Base_v66b4   bridge v6.5 to v6.6 on Base, cumulative steps 1 to 4
                                     (1 code fixes, 2 costs, 3 Turkish supply and reserve rules,
                                      4 hydro and other countries)
  Int_<case>_v66                     full v6.6 (step 5 adds solar, wind and demand) for the test cases
Generator and storage files start from the two-year twins of the v6.5 files (start years rounded to even
years, not to the 5-year grid): with fCommitNextModelYear = 1 the 5-year runs build them as v6.5 did, and
one file serves both grids.

The blocks are the modules tools/v66/b*.py (interface in tools/v66/api.py).

Usage, from the EPM folder with gams_env:
  python -I -B tools/build_v66.py build [--out DIR] [--blocks b1,b3] [--cases Base,BSSC]
  python -I -B tools/build_v66.py check [--blocks ...] [--cases ...]
build writes the files into --out (the data folder by default) and runs every check; check builds in
memory, writes nothing and runs the checks.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from v66.api import DATA, Ctx, read_table, same_table, write_table  # noqa: E402

SCEN_IN = "scenarios_v65.csv"
SCEN_OUT = "scenarios_v66.csv"
CASES = ["Base", "BSSC", "GECO", "Onland2R", "AllCorridors", "FreeExp", "FreeExpTR"]
TWIN_PARAMS = {"pGenDataInput", "pStorageDataInput"}
BRIDGE = [1, 2, 3, 4]
FINAL = 5


def die(msg):
    print("ERROR:", msg)
    sys.exit(1)


def load_blocks(names=None):
    blocks = []
    for path in sorted((TOOLS / "v66").glob("b*.py")):
        key = path.stem.split("_")[0]
        if names and key not in names:
            continue
        spec = importlib.util.spec_from_file_location("v66_" + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.KEY = key
        blocks.append(mod)
    return sorted(blocks, key=lambda m: (m.STEP, m.KEY))


def config_map(data):
    df = read_table(data / "config.csv")
    return dict(zip(df["paramNames"], df["file"]))


def column_map(data, column, config):
    df = read_table(data / SCEN_IN)
    if column not in df.columns:
        die("column %s not in %s" % (column, SCEN_IN))
    first = df.columns[0]
    m = dict(config)
    for p, v in zip(df[first], df[column]):
        if p and v:
            m[p] = v
    return m


def is_file(v):
    return isinstance(v, str) and (v.endswith(".csv") or v.endswith(".opt"))


def source_rel(param, rel, data):
    """The two-year twin of a five-year generator or storage file, when it exists."""
    if param in TWIN_PARAMS and "_s5" in rel:
        twin = rel.replace("_s5", "_2y")
        if (data / twin).is_file():
            return twin
    return rel


def out_name(rel, step):
    p = Path(rel)
    stem = re.sub(r"_(s5|2y)(?=_|$)", "", p.stem)
    hits = list(re.finditer(r"_v\d+[a-z]?(?=_|$)", stem))
    if hits:
        h = hits[-1]
        stem = stem[:h.start()] + stem[h.end():]
    suffix = "_v66" if step == FINAL else "_v66b%d" % step
    return (p.parent / (stem + suffix + p.suffix)).as_posix()


def apply_settings(df, values):
    df = df.copy()
    abbr = df.columns[1]
    for k, v in values.items():
        mask = df[abbr] == k
        if mask.any():
            df.loc[mask, df.columns[2]] = str(v)
        else:
            df.loc[len(df)] = [k, k, str(v)]
    return df


def build_target(case, step, blocks, data, config, outputs, notes):
    """Tables and file map of one column (case, step); new or changed tables go into outputs."""
    files = column_map(data, "Int_%s_v65_5y" % case, config)
    ctx = Ctx(step=step, case=case, data=data, files=files)
    active = [b for b in blocks if b.STEP <= step]
    settings = {}
    for b in active:
        if hasattr(b, "settings"):
            settings.update(b.settings(ctx))
    mapping, tables = {}, {}
    for param, rel in files.items():
        if not is_file(rel) or not rel.endswith(".csv"):
            mapping[param] = rel
            continue
        src = source_rel(param, rel, data)
        if not (data / src).is_file():
            die("%s: %s missing" % (param, src))
        df0 = read_table(data / src)
        df = df0.copy()
        df.attrs = dict(df0.attrs)
        for b in active:
            if hasattr(b, "transform"):
                r = b.transform(param, src, df, ctx)
                if r is not None:
                    r.attrs.update(df.attrs)
                    df = r
        for b in active:  # rules that must also hold on the rows added by later blocks
            if hasattr(b, "finalize"):
                r = b.finalize(param, src, df, ctx)
                if r is not None:
                    r.attrs.update(df.attrs)
                    df = r
        if param == "pSettings" and settings:
            df = apply_settings(df, settings)
            df.attrs.update(df0.attrs)
        if same_table(df0, df):
            mapping[param] = src
        else:
            new = out_name(rel, step)
            if new in outputs and not same_table(outputs[new], df):
                die("%s comes out differently for two columns (case %s, step %d)" % (new, case, step))
            outputs[new] = df
            mapping[param] = new
        tables[param] = df
    for b in active:
        if hasattr(b, "new_files"):
            for rel, df in b.new_files(ctx).items():
                if rel in outputs and not same_table(outputs[rel], df):
                    die("%s created differently by two blocks or columns" % rel)
                outputs[rel] = df
        if hasattr(b, "scenario_rows"):
            for param, rel in b.scenario_rows(ctx).items():
                mapping[param] = rel
                if rel in outputs:
                    tables[param] = outputs[rel]
                elif (data / rel).is_file():
                    tables[param] = read_table(data / rel)
    notes.extend(ctx.notes)
    return mapping, tables, ctx


def run_checks(case, step, blocks, tables, ctx):
    failures = []
    gen = tables.get("pGenDataInput")
    if gen is not None and gen.iloc[:, 0].duplicated().any():
        failures.append("pGenDataInput: duplicate generator names %s"
                        % gen.loc[gen.iloc[:, 0].duplicated(), gen.columns[0]].tolist()[:10])
    st = tables.get("pSettings")
    if st is not None and st[st.columns[1]].replace("", pd.NA).dropna().duplicated().any():
        failures.append("pSettings: duplicate abbreviations")
    for b in blocks:
        if b.STEP <= step and hasattr(b, "checks"):
            ctx.verified.clear()
            fails = b.checks(tables, ctx)
            tag = "%s step %d %s" % (b.KEY, step, case)
            print("  %-26s %s" % (tag, "PASS" if not fails else "FAIL"))
            for v in ctx.verified:
                print("      ok   ", v)
            for f in fails:
                print("      FAIL ", f)
            failures.extend("%s: %s" % (tag, f) for f in fails)
    return failures


def provenance(notes):
    lines = ["## v6.6 (rerun table of 24 December 2026, tools/build_v66.py)", ""]
    seen = set()
    for row, param, rel, text in notes:
        key = (row, param, rel, text)
        if key in seen:
            continue
        seen.add(key)
        lines.append("- %s | %s | %s: %s" % (row, param, rel, text))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "check"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--cases", default=",".join(CASES))
    args = ap.parse_args()
    data = DATA
    out = Path(args.out) if args.out else DATA
    names = set(args.blocks.split(",")) if args.blocks else None
    blocks = load_blocks(names)
    print("blocks:", ", ".join("%s (step %d)" % (b.KEY, b.STEP) for b in blocks))
    config = config_map(data)
    cases = args.cases.split(",")
    targets = ([("Base", s) for s in BRIDGE] if "Base" in cases else []) + [(c, FINAL) for c in cases]
    outputs, notes, columns, failures = {}, [], {}, []
    for case, step in targets:
        name = "Int_%s_v66" % case if step == FINAL else "Int_%s_v66b%d" % (case, step)
        mapping, tables, ctx = build_target(case, step, blocks, data, config, outputs, notes)
        columns[name] = {p: v for p, v in mapping.items() if config.get(p) != v}
        print("column", name)
        failures += run_checks(case, step, blocks, tables, ctx)
    params = []
    for cols in columns.values():
        for p in cols:
            if p not in params:
                params.append(p)
    scen = pd.DataFrame({"paramNames": params})
    for name, cols in columns.items():
        scen[name] = [cols.get(p, "") for p in params]
    scen.attrs["bom"] = True
    if args.command == "build":
        for rel, df in outputs.items():
            write_table(df, out / rel)
        write_table(scen, out / SCEN_OUT)
        (out / "DATA_SOURCES_v66.md").write_text(provenance(notes), encoding="utf-8")
        print("written: %d files, %s, DATA_SOURCES_v66.md into %s" % (len(outputs), SCEN_OUT, out))
    print("RESULT:", "PASS" if not failures else "FAIL (%d)" % len(failures))
    for f in failures:
        print("  ", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
