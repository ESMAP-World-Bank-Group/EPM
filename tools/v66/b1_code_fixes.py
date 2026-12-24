"""Bridge step 1: the code fixes alone (rows "Committed plants off the model grid" and
"Hour order of the representative days"). No input value changes: the committed-plant rule is switched on
and the hour map with the labels of the Black Sea files (t01 to t24) is passed as mapTS."""
from v66.api import num

STEP = 1
ROWS = ["Committed plants off the model grid", "Hour order of the representative days"]
MAP_TS = "dispatch_map_ts_t01.csv"


def settings(ctx):
    ctx.note(ROWS[0], "pSettings", "pSettings", "fCommitNextModelYear = 1 (committed plants built in the first "
             "model year at or after StYr; code commit 5b14c620)")
    return {"fCommitNextModelYear": "1"}


def scenario_rows(ctx):
    ctx.note(ROWS[1], "mapTS", MAP_TS, "copy of resources/dispatch/dispatch_map_ts.csv with the hour labels "
             "t01 to t24 of the Black Sea files, so that each representative day starts at t01 (00:00 UTC) "
             "instead of t10")
    return {"mapTS": MAP_TS}


def checks(final, ctx):
    fails = []
    st = final.get("pSettings")
    row = st[st[st.columns[1]] == "fCommitNextModelYear"] if st is not None else None
    if row is None or row.empty or num(row.iloc[0, 2]) != 1:
        fails.append("pSettings: fCommitNextModelYear is not 1")
    else:
        ctx.check_note("fCommitNextModelYear = 1")
    m = final.get("mapTS")
    if m is None:
        fails.append("mapTS not set")
    else:
        labels = list(dict.fromkeys(m["hourlabel"]))[:24]
        if labels != ["t%02d" % i for i in range(1, 25)] or len(m) != 8760:
            fails.append("mapTS: labels or row count unexpected")
        else:
            ctx.check_note("mapTS: 8,760 rows, hours t01 to t24 in order")
    return fails
