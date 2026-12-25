"""Shared interface of the v6.6 builder blocks (tools/build_v66.py runs them).

A block is a module tools/v66/bN_<name>.py that defines:

    STEP = k                       bridge step of the block, 1 to 5 (the Base bridge column of step k carries
                                   every block with STEP <= k; the final v6.6 columns carry all blocks)
    ROWS = ["...", ...]            names of the rows of the rerun table (table 2) the block implements

and any of these functions (all optional):

    transform(param, rel, df, ctx) -> DataFrame or None
        Called for every input file read by the column being built, in step order. param is the EPM
        parameter name (pGenDataInput, pAvailability, ...), rel the file path relative to the data folder,
        df the table as strings (cells untouched unless changed). Return the changed table, or None when
        the block does not concern this file. Must depend on (param, rel, df) only, never on the case: one
        file read by several cases must come out the same for all of them.
    new_files(ctx) -> {rel: DataFrame}
        Files the block creates (written as given, relative to the data folder).
    settings(ctx) -> {Abbreviation: value}
        Rows to set in pSettings (added when absent).
    scenario_rows(ctx) -> {param: rel}
        Parameters the columns must point to (for example a new file the block creates).
    finalize(param, rel, df, ctx) -> DataFrame or None
        Called for every input file of the column once the transforms of all active blocks are done, in step
        order. A rule that must also hold on the rows added by later blocks (a value set on every row) goes
        here. Same contract as transform.
    checks(final, ctx) -> [str]
        Verification of the block's rows on the final tables of one column: final maps param to the
        DataFrame as written; return the failures (an empty list means pass). Use ctx.check_note(text)
        to report what was verified.

Tables are read with dtype=str and keep_default_na=False, so untouched cells are written back exactly as
they were. Use num() to read a cell as a number and fmt() to write one.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

EPM = Path(__file__).resolve().parents[2]
DATA = EPM / "epm" / "input" / "data_blacksea"
BLACKSEA = EPM.parent


def read_table(path) -> pd.DataFrame:
    """A csv as strings, with the BOM noted in df.attrs['bom'] so that write_table can keep it."""
    raw = Path(path).read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    df.attrs["bom"] = bom
    return df


def write_table(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = df.to_csv(index=False, lineterminator="\n")
    data = text.encode("utf-8")
    if df.attrs.get("bom"):
        data = b"\xef\xbb\xbf" + data
    path.write_bytes(data)


def num(x):
    """A cell as a float, or None when empty or not a number."""
    try:
        v = float(str(x).strip())
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def fmt(v) -> str:
    """A number as text: integers without decimals, others with up to 6 significant decimals."""
    if v is None:
        return ""
    v = float(v)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return ("%.6f" % v).rstrip("0").rstrip(".")


def same_table(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and a.shape == b.shape and (a.values == b.values).all()


@dataclass
class Ctx:
    step: int
    case: str
    data: Path = DATA
    out: Path = DATA
    files: dict = field(default_factory=dict)   # param -> rel path of the v6.5 column being built
    notes: list = field(default_factory=list)   # provenance: (row, param, rel, text)
    verified: list = field(default_factory=list)

    def note(self, row: str, param: str, rel: str, text: str) -> None:
        self.notes.append((row, param, rel, text))

    def check_note(self, text: str) -> None:
        self.verified.append(text)

    def source(self, rel) -> pd.DataFrame:
        """Any file of the data folder, read only (v6.5 inputs, proposal files placed there)."""
        return read_table(self.data / rel)

    def blacksea(self, rel) -> Path:
        """Path of a file under blacksea_2026 (Data, deck_generators): proposal files of the other sessions."""
        return BLACKSEA / rel

    def zone_country(self) -> dict:
        """Zone to country map of the column (zcmap)."""
        df = read_table(self.data / self.files.get("zcmap", "zcmap.csv"))
        zc = [c for c in df.columns if c.lower() in ("z", "zone")][0]
        cc = [c for c in df.columns if c.lower() in ("c", "country")][0]
        return dict(zip(df[zc], df[cc]))
