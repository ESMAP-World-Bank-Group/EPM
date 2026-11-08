"""Assemble the CASA data brief: context, data assessment, EPM data sources.

The brief is a single offline HTML file for colleagues.  Its context and
assessment come from the CASA regional note, transplanted section by section and
reduced to English; its third tab is generated from the build configuration, so
it cannot drift from what the model actually reads.

Every map is redrawn on the World Bank official boundaries -- see maps.py -- and
river labels are toned down through the stylesheet rather than by touching the
baked SVG.

Usage:
    python build.py --note ... --countries ... --boundaries ... --out ...
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from casa_brief import note as N          # noqa: E402
from casa_brief import maps as MAPS       # noqa: E402
from casa_brief import sources as SRC     # noqa: E402
from casa_brief import labels as L        # noqa: E402
from casa_brief import mix as MIX         # noqa: E402
from casa_brief import calib as CAL       # noqa: E402
from casa_brief import figures as FIG     # noqa: E402

COUNTRIES = ["KAZ", "UZB", "TKM", "KGZ", "TJK", "AFG", "PAK"]

# Sections of a country pane the brief does not carry: the brief is a fact
# sheet, so the essay sections go and the tables, maps and figures stay.  The
# regional pane loses its narrative the same way, in regional_pane.
DROP_SECTIONS = {"demand - trend", "retail tariff", "sector schema",
                 "key issues"}

# the capacity mix leaves the run of sections: it is set beside the key figures
MIX_SECTION = "capacity mix"

# Boxed commentary that survives deprose because it is not a <p class="brief">.
DROP_BOXES = ["casabox"]

TABS = [("t1", "I. Context"),
        ("t2", "II. Data assessment"),
        ("t3", "III. EPM data sources"),
        ("t4", "IV. Representative days &amp; calibration")]

# The tab of the note the assessment tab is taken from; it changes number here.
ASSESSMENT_SRC = "t5"


def norm(title: str) -> str:
    """Fold a section title so em dashes and case cannot break a match."""
    t = re.sub(r"[–—]", "-", N.text(title)).lower()
    return re.sub(r"\s+", " ", t).strip()


# -- pieces of the note ------------------------------------------------------

PROSE = re.compile(r'<p class="brief">.*?</p>', re.S)


def deprose(html: str) -> str:
    """Drop the narrative paragraphs: the brief carries facts, not commentary."""
    html = PROSE.sub("", html)
    for cls in DROP_BOXES:
        while True:
            i = html.find('<div class="%s"' % cls)
            if i < 0:
                break
            html = html[:i] + html[i + len(balanced_div(html, i)):]
    return html


def clean(html: str) -> str:
    """English, unbolded, French labels named, and on the brief's palette.

    The fuel colours reach far beyond the maps -- capacity rings, plant tables,
    legend swatches -- so the swap belongs on every block that is transplanted,
    not on the drawings alone.
    """
    return L.retint(L.translate(N.clean(html)))


def keep_bold(html: str) -> str:
    """clean(), except the value in a legend row keeps its <b>.

    A donut legend row is label then value, and the stylesheet pushes the value
    to the right edge by targeting that <b>.  Unbolding the block runs the two
    into each other, so this is the one transplant that keeps the tag.
    """
    return L.retint(L.translate(N.english(html)))


# a block that introduces the row it opens -- a section heading or a country
# name -- and belongs above the row rather than in one of its columns
HEAD_LINE = re.compile(r'^\s*(<h4 class="mh">.*?</h4>'
                       r'|<div class="cty-head">.*?</div>)', re.S)


def head_row(metrics: str, mix: str, title: str = "Capacity mix") -> str:
    """Key figures and the capacity mix side by side, above the map.

    Both were stacked, which pushed the map a screen down and left the figures
    reading as a wall.  The numbers and the mix answer the same question, so
    they are set as two columns of one header row.
    """
    m = HEAD_LINE.match(metrics)
    top, body = (m.group(1), metrics[m.end():]) if m else ("", metrics)
    mix = balance_divs(mix)
    if "<svg" not in mix:
        return top + balance_divs(body)
    return ('%s<div class="headrow"><div class="hr-kpi">%s</div>'
            '<div class="hr-mix"><div class="hr-t">%s</div>%s</div></div>'
            % (top, balance_divs(body), title, mix))


def is_empty(html: str) -> bool:
    """True once a section has nothing left but whitespace and empty markup."""
    return not N.text(html) and not re.search(r"<(?:svg|table|img)\b", html)


def take(pane: str, *titles: str) -> str:
    """Concatenate the named sections of a pane, with their headings kept."""
    want = [norm(t) for t in titles]
    found = {}
    for name, body in N.sections(pane):
        found[norm(name)] = (name, body)
    out = []
    for key, title in zip(want, titles):
        if key not in found:
            raise KeyError("%s not in pane (have: %s)" % (title, sorted(found)))
        name, body = found[key]
        body = deprose(clean(body))
        if is_empty(body):
            continue
        out.append('<h4 class="mh">%s</h4>%s' % (N.text(name), body))
    return "".join(out)


def lead(pane: str) -> str:
    """The pane preamble: the name and key-figure row above the first h4."""
    return deprose(clean(N.sections(pane)[0][1].split(">", 1)[1]))


def drop_columns(table_html: str, headers) -> str:
    """Remove the columns whose header text matches one of headers."""
    rows = re.findall(r"<tr[^>]*>.*?</tr>", table_html, re.S)
    if not rows:
        return table_html
    cells = re.findall(r"<t[hd][^>]*>.*?</t[hd]>", rows[0], re.S)
    want = [norm(x) for x in headers]
    kill = [i for i, c in enumerate(cells) if norm(c) in want]
    for i in reversed(kill):
        table_html = drop_column(table_html, i)
    return drop_credit(table_html, headers)


WORDS = re.compile(r"[a-z]{5,}")


def drop_credit(html: str, headers) -> str:
    """Take the sentence that sources a dropped column out of the credit line.

    A table credit names its columns one sentence each, so a column that goes
    leaves a sentence sourcing a number nobody can see any more.
    """
    gone = {w for h in headers for w in WORDS.findall(h.lower())}

    def one(m):
        keep = [s for s in re.split(r"(?<=\.)\s+", m.group(2))
                if not gone & set(WORDS.findall(s.lower()))]
        return "%s%s%s" % (m.group(1), " ".join(keep), m.group(3))
    return re.sub(r'(<(?:p|div) class="(?:note|srcs)">)(.*?)(</(?:p|div)>)',
                  one, html, flags=re.S)


def map_block(svg: str, legend: str, credit: str = "") -> str:
    """A reworked map, its controls, and the note's own legend set beside it.

    The legend goes in a column of its own to the right, so the drawing keeps the
    full width of the frame and the keys read as a list rather than a paragraph
    running under the map.  The line below the map names sources and nothing
    else: what the drawing means is the legend's job.

    Maps that carry plant dots get a size control next to the zoom buttons --
    dense countries want small dots, sparse ones want them big.
    """
    plants = 'class="pl"' in svg
    size = ('<span class="psz-w"><span class="psz-l">plants</span>'
            '<input class="psz" type="range" min="0.4" max="2.4" step="0.1" '
            'value="1"></span>') if plants else ""
    return ('<div class="imap-box"><div class="imap-main">'
            '<div class="imap-btns">'
            '<button class="zb" data-z="in">+</button>'
            '<button class="zb" data-z="out">&minus;</button>'
            '<button class="zb" data-z="reset">reset</button>%s</div>'
            '<div class="imap-wrap">%s</svg></div>'
            '<div class="mapcap disc">%s %s</div></div>'
            '<aside class="imap-side">%s</aside></div>'
            % (size, svg, credit, MAPS.DISCLAIMER, legend))


def balanced_div(html: str, start: int) -> str:
    """The div opening at start, up to and including the tag that closes it."""
    depth, pos = 0, start
    while True:
        nxt_open = html.find("<div", pos + 1)
        nxt_close = html.find("</div>", pos + 1)
        if nxt_close < 0:
            return html[start:]
        if 0 <= nxt_open < nxt_close:
            depth += 1
            pos = nxt_open
        elif depth:
            depth -= 1
            pos = nxt_close
        else:
            return html[start:nxt_close + len("</div>")]


DIV_TAG = re.compile(r"<div\b|</div>")


def balance_divs(html: str) -> str:
    """Drop the closing tags that close nothing, close what is left open.

    Sections are cut at the headings the note wrote, and the note wraps some of
    them in a layout box opened before the heading.  A slice therefore comes
    back with its opening <div> left behind in the previous slice.  The orphan
    </div> that remains ends the pane early, and everything after it becomes a
    sibling of the pane -- which is how a country's tables ended up on show in
    the regional view.  Every pane is balanced before it is wrapped.
    """
    out, depth, pos = [], 0, 0
    for m in DIV_TAG.finditer(html):
        if m.group(0) == "<div":
            depth += 1
        elif depth:
            depth -= 1
        else:                                   # closes nothing: drop it
            out.append(html[pos:m.start()])
            pos = m.end()
    out.append(html[pos:])
    return "".join(out) + "</div>" * depth


def legends_in(note: str, finder) -> dict:
    """{map key: legend html} -- the block the note draws under each map."""
    out = {}
    panes = [(m.group(1), m.start()) for m in finder.PANE.finditer(note)]
    for i, (pid, start) in enumerate(panes):
        end = panes[i + 1][1] if i + 1 < len(panes) else len(note)
        seg = note[start:end]
        for n, m in enumerate(finder.SVG.finditer(seg)):
            after = seg.find("</svg>", m.start()) + len("</svg>")
            k = seg.find('<div class="imap-legend">', after, after + 400)
            out["%s#%d" % (pid, n)] = (N.clean(balanced_div(seg, k))
                                       if k >= 0 else "")
    return out


# -- tab I -------------------------------------------------------------------

# Columns of the regional comparison table the brief drops.  The first two go
# because the country panes no longer carry the retail tariff or the sector
# schema either; the third states what a country is for in the study, which is
# a judgement written by hand rather than a figure read off the model.
DROP_COLUMNS = ["Sector structure", "Res. price ($/kWh)",
                "Regional / CASA role"]

GRID_CREDIT = ("Grid: OpenStreetMap &middot; plants: Global Energy Monitor "
               "&middot; boundaries: World Bank.")


def regional_pane(note: str, reworked: dict, legends: dict) -> str:
    pane = N.pane(note, "sp-REG")
    a = []
    a.append(lead(pane))
    a.append(head_row(take(pane, "Regional key figures"),
                      MIX.donut(reworked["sp-REG#1"]),
                      "Installed capacity, whole region"))
    a.append(drop_columns(take(pane, "Key-metrics comparison"), DROP_COLUMNS))

    a.append('<h4 class="mh">The region on the ground</h4>')
    a.append(map_block(reworked["sp-REG#0"], legends.get("sp-REG#0", ""),
                       GRID_CREDIT))

    # the folded map carries what two maps of the note used to carry, so it is
    # read with both their legends: one column of keys, no sentence under it
    a.append('<h4 class="mh">Capacity, synchronous zones and interconnections</h4>')
    a.append(map_block(
        reworked["sp-REG#1"],
        MAPS.link_ink(legends.get("sp-REG#2", "")) + legends.get("sp-REG#1", ""),
        "Ring centre: total GW. Capacity: Global Energy Monitor &middot; "
        "boundaries: World Bank."))
    a.append(take(pane, "Regional interconnections"))

    a.append('<h4 class="mh">The CASA-1000 corridor</h4>')
    a.append(corridor_map(note))

    return ('<div class="subpane active" id="sp-REG">%s</div>'
            % balance_divs("".join(a)))


def corridor_map(note: str) -> str:
    """The CASA-1000 route map and its caption, lifted from the project tab."""
    k = note.find('viewBox="0 0 900 620"')
    start = note.rfind("<svg", 0, k)
    end = note.find("</svg>", k) + 6
    svg = L.round_hydro(L.translate(note[start:end])).replace(
        'aria-label="Carte du corridor CASA-1000"',
        'aria-label="Map of the CASA-1000 corridor"')
    m = re.search(r"<figcaption>(.*?)</figcaption>", note[end:end + 4000], re.S)
    credit = N.text(N.clean(m.group(1))).split(". ")[1] + "." if m else ""
    return ('<div class="mapfig">%s<div class="mapcap disc">%s %s</div></div>'
            % (svg, credit, MAPS.DISCLAIMER))


def country_pane(note: str, code: str, reworked: dict, legends: dict,
                 figures: dict) -> str:
    pane = N.pane(note, "sp-" + code)
    secs = N.sections(pane)[1:]
    mix = "".join(keep_bold(b) for n, b in secs if norm(n) == MIX_SECTION)
    # the same four figures for every country, in place of whatever number
    # the note happened to open on
    metrics = lead(pane)
    if code in figures:
        head = HEAD_LINE.match(metrics)
        metrics = (head.group(1) if head else "") + FIG.row(figures[code])
    a = [head_row(metrics, mix)]
    keep = [(name, body) for name, body in secs
            if norm(name) not in DROP_SECTIONS and norm(name) != MIX_SECTION]
    for name, body in keep:
        if 'svg class="imap"' in body:
            a.append('<h4 class="mh">%s</h4>' % N.text(name))
            a.append(map_block(reworked["sp-%s#0" % code],
                               legends.get("sp-%s#0" % code, ""), GRID_CREDIT))
            continue
        body = deprose(clean(body))
        if is_empty(body):
            continue
        a.append('<h4 class="mh">%s</h4>%s' % (N.text(name), body))
    return ('<div class="subpane" id="sp-%s">%s</div>'
            % (code, balance_divs("".join(a))))


EXPLORER = "https://regional-power-explorer.vercel.app/region/casa"


def tab_context(note: str, reworked: dict, legends: dict,
                figures: dict) -> str:
    subtabs = ['<div class="subtabs">'
               '<button class="subtab active" data-sub="REG">Regional</button>']
    for c in COUNTRIES:
        subtabs.append('<button class="subtab" data-sub="%s">%s</button>' % (c, c))
    subtabs.append("</div>")
    panes = [regional_pane(note, reworked, legends)]
    panes += [country_pane(note, c, reworked, legends, figures)
              for c in COUNTRIES]
    return ('<section class="tab active" id="t1">%s%s</section>'
            % ("".join(subtabs), "".join(panes)))


# -- tab II ------------------------------------------------------------------

ID_CELL = re.compile(r'<td class="id">([^<]*?)\s*<span class="muted small">'
                     r'\((.*?)\)</span>\s*</td>', re.S)


BARE_CELL = re.compile(r'<td class="id">([A-Za-z][\w /]*?)'
                       r'(?:\s*\(([^()<]*)\))?</td>')


def _ident_html(ident: str, anchors: dict) -> str:
    link = anchors.get(ident)
    code = "<code>%s</code>" % ident
    return '<a href="#%s">%s</a>' % (link, code) if link else code


# The note names the hydro row by its physics: inflows and storage. The model
# reads neither. What it reads for hydro is an availability, so the row is
# named for the parameter it feeds, like every other row of these matrices.
RENAMED_ROWS = {"Hydro": ("Hydro availability", "pAvailability")}


def invert_id_column(html: str, anchors: dict, names: dict) -> str:
    """Put the plain name first and the EPM identifier in the parentheses."""
    def swap(m):
        ident, plain = m.group(1).strip(), N.text(m.group(2))
        if ident in RENAMED_ROWS:
            plain, ident = RENAMED_ROWS[ident]
        plain = plain[:1].upper() + plain[1:]
        return ('<td class="id">%s <span class="muted small">(%s)</span></td>'
                % (plain, _ident_html(ident, anchors)))

    def bare(m):
        cell, aside = m.group(1).strip(), (m.group(2) or "").strip()
        idents = [p.strip() for p in cell.split("/")]
        known = [i for i in idents if i in names]
        if not known:
            return m.group(0)
        plain = aside or " / ".join(names[i] for i in known)
        plain = plain[:1].upper() + plain[1:]
        return ('<td class="id">%s <span class="muted small">(%s)</span></td>'
                % (plain, " / ".join(_ident_html(i, anchors) for i in idents)))

    return BARE_CELL.sub(bare, ID_CELL.sub(swap, html))


def drop_epm_status(html: str) -> str:
    """Remove the EPM status heading and its table: that is tab III now."""
    out, pos = [], 0
    for m in re.finditer(r'<h4[^>]*>(?:(?!</h4>).)*?EPM data status'
                         r'(?:(?!</h4>).)*?</h4>', html, re.S):
        end = html.find("</table>", m.end())
        if end < 0:
            continue
        end += len("</table>")
        # the table sits in a scroll wrapper: take the divs it opened with it
        while True:
            cut = html[m.start():end]
            owed = (len(re.findall(r"<div[\s>]", cut))
                    - len(re.findall(r"</div>", cut)))
            if owed <= 0:
                break
            nxt = html.find("</div>", end)
            if nxt < 0:
                break
            end = nxt + len("</div>")
        out.append(html[pos:m.start()])
        pos = end
    out.append(html[pos:])
    return "".join(out)


def drop_column(table_html: str, index: int) -> str:
    """Remove one column from a simple table, header and body alike."""
    def strip_row(m):
        row = m.group(0)
        cells = re.findall(r"<t[hd][^>]*>.*?</t[hd]>", row, re.S)
        if len(cells) <= index:
            return row
        keep = cells[:index] + cells[index + 1:]
        head = row[:row.find(cells[0])]
        tail = row[row.rfind(cells[-1]) + len(cells[-1]):]
        return head + "".join(keep) + tail
    return re.sub(r"<tr[^>]*>.*?</tr>", strip_row, table_html, flags=re.S)


# Sentences of the note that describe a table this brief no longer carries.
STALE_PROSE = [
    ("the studies and data already available, and the EPM data status parameter "
     "by parameter (Black Sea format).",
     "the studies and data already available. What the model reads for each "
     "parameter is in tab III."),
]


# The inventory credits the colleagues who assembled the data request, and
# speaks in the first person about it.  The brief keeps the file and drops the
# byline: a source is identified by what it is, not by who sent it.  These are
# patterns rather than sentences because the note wraps its lines where it
# likes, and a literal match would break on a newline that means nothing.
BYLINES = [
    (re.compile(r"Donghui's data request \(August\s+2026\)"),
     "The 2026 data request"),
    (re.compile(r"\(gabarit[^)]*annexe de ([^)]+)\)"),
     r"(annex to \1)"),
    # an internal folder named in prose is the same path drop_paths takes out of
    # the tables, so it leaves the same way
    (re.compile(r"\s*(?:the one in |celui de )?"
                r"<code>(?:Context|data_collection|\w+_planning_sharefolder)"
                r"/[^<]*</code>"),
     ""),
    (re.compile(r"CASA CENTRAL ASIA DATA REQUEST"),
     "CASA Central Asia data request"),
]


def inner_section(note: str, sid: str) -> str:
    """The content of one <section> of the note, its own tags excluded."""
    i = note.find('id="%s"' % sid)
    if i < 0:
        raise KeyError(sid)
    start = note.index(">", i) + 1
    depth, pos = 0, start
    while True:
        nxt_open = note.find("<section", pos)
        nxt_close = note.find("</section>", pos)
        if nxt_close < 0:
            return note[start:]
        if 0 <= nxt_open < nxt_close:
            depth += 1
            pos = nxt_open + 8
        elif depth:
            depth -= 1
            pos = nxt_close + 10
        else:
            return note[start:nxt_close]


# The reading order of the assessment tab, by the start of each heading.
ASSESSMENT_ORDER = ["availability matrix - parameter",
                    "source #1 by data category",
                    "country-by-country detail",
                    "publicly accessible online sources",
                    "availability matrix - public sources",
                    "actual vintage",
                    "the source to build",
                    "full inventory"]

# Working notes for the modelling team, not for the readers of the brief.
# "the source to build" described a target folder and a tracking tool that the
# data phase did not end up using; what the model reads is tab III.  The vintage
# block dated the blocks of the 2020 model one by one, which tab III now does
# from the build itself, source by source and country by country.  The
# country-by-country detail and the full inventory listed, in prose, the studies
# and the files behind those same blocks: tab III names every source the model
# reads, country by country and parameter by parameter, from the build itself.
DROP_BLOCKS = ["to complete this tab", "the source to build", "actual vintage",
               "country-by-country detail", "full inventory"]

H2 = re.compile(r'<h2 class="sec">(.*?)</h2>', re.S)


def reorder(seg: str, order: list, drop: list) -> str:
    """Reorder the h2 blocks of the tab; blocks not named keep their place."""
    parts = re.split(r'(<h2 class="sec">)', seg)
    blocks = [(N.text(N.english(H2.search(parts[i] + parts[i + 1]).group(1))).lower(),
               parts[i] + parts[i + 1])
              for i in range(1, len(parts), 2)]
    blocks = [(t.replace("—", "-").replace("×", "x"), b)
              for t, b in blocks]
    blocks = [(t, b) for t, b in blocks
              if not any(t.startswith(d) for d in drop)]

    def rank(item):
        for i, key in enumerate(order):
            if item[0].startswith(key):
                return i
        return len(order)
    return parts[0] + "".join(b for _t, b in sorted(blocks, key=rank))


def drop_heading(html: str, title: str) -> str:
    """Remove one h4 and everything under it, up to the next heading."""
    for m in re.finditer(r"<h4[^>]*>(?:(?!</h4>).)*?</h4>", html, re.S):
        if not N.text(m.group(0)).lower().startswith(title):
            continue
        start = m.start()
        # a heading that opens a box takes the box with it
        box = re.search(r"<div[^>]*>\s*$", html[:start])
        if box:
            start = box.start()
            end = start + len(balanced_div(html, start))
        else:
            nxt = re.search(r"<h[234][ >]", html[m.end():])
            end = m.end() + (nxt.start() if nxt else len(html) - m.end())
        cut = html[start:end]
        if (len(re.findall(r"<div[\s>]", cut))
                != len(re.findall(r"</div>", cut))):
            return html
        return html[:start] + html[end:]
    return html


# The note is a briefing paper: it argues a case.  Its callout boxes carry a
# verdict ("far greener than assumed"), a meeting outcome, the names of the
# people who agreed it and the date they did, and its opening paragraph scores
# the coverage out of a hundred.  None of that is read from the build config,
# the build report or the deployment, so none of it can be regenerated when the
# data move: it would sit on the page ageing quietly while every figure around
# it stayed current.  The brief carries only what it can rebuild, so both go.
CALLOUT = re.compile(r'<div class="callout[^"]*"')
LEAD = re.compile(r'<p class="lead">.*?</p>', re.S)


MISS_ROW = re.compile(r'<tr class="miss">.*?</tr>\s*', re.S)
GRP_ROW = re.compile(r'<tr class="grp">.*?</tr>\s*', re.S)


def drop_missing_rows(html: str) -> str:
    """Drop the inventory rows for documents nobody holds.

    The note keeps a chase list: papers wanted, named by their author, with no
    copy on disk.  A brief that reports what the model reads has no use for a
    document that fed nothing into it, and the list only stays true as long as
    somebody maintains it by hand.  The rows carry the note's own "miss" class,
    so the rule needs no title and no name; a group heading left with nothing
    under it goes the same way.
    """
    html = MISS_ROW.sub("", html)
    while True:
        for m in GRP_ROW.finditer(html):
            rest = html[m.end():].lstrip()
            if rest.startswith('<tr class="grp">') or rest.startswith("</t"):
                html = html[:m.start()] + html[m.end():]
                break
        else:
            return html


def drop_callouts(html: str) -> str:
    """Remove every callout box, nested markup and all."""
    while True:
        m = CALLOUT.search(html)
        if not m:
            return html
        box = balanced_div(html, m.start())
        html = html[:m.start()] + html[m.start() + len(box):]


PATH_HEADERS = ["Emplacement", "Location", "EmplacementLocation"]


def drop_paths(html: str) -> str:
    """Remove the column that names where a file sits on the analyst's disk.

    An internal path is not a reference: it means nothing to a reader who does
    not have the drive mounted, and it is the widest column of every inventory.
    Applied table by table, so a table without the column is left alone.
    """
    def one(m):
        return drop_columns(m.group(0), PATH_HEADERS)
    return re.sub(r"<table[^>]*>.*?</table>", one, html, flags=re.S)


def drop_lead(html: str) -> str:
    """Remove the paragraph that opens a tab by grading it."""
    return LEAD.sub("", html, count=1)


HEAD = re.compile(r"(<th\b[^>]*>)([^<]+)(</th>)")

# The note wrote its column heads as questions.  A column head is a label.
RENAMED_HEADS = {"What is still missing": "Missing"}

# Under a column of what is missing, "nothing" reads both ways: the note wrote
# it for a country that has no source at all, and for a block with no gap left.
# Each is said with the word that carries only one of the two meanings.
GAPS = [(re.compile(r"\b([A-Z]{2,4}): nothing\."), r"\1: no data."),
        (re.compile(r"(<td\b[^>]*>)\s*Nothing\b"), r"\1None")]


def rename_heads(html: str) -> str:
    """Give the columns the note phrased as questions their plain label."""
    return HEAD.sub(
        lambda m: m.group(1) + RENAMED_HEADS.get(m.group(2).strip(),
                                                 m.group(2)) + m.group(3),
        html)


def plain_gaps(html: str) -> str:
    """Say a gap, and the absence of one, in words that read only one way."""
    for pat, fresh in GAPS:
        html = pat.sub(fresh, html)
    return html


CELL = re.compile(r"(<td\b[^>]*>)(.*?)(</td>)", re.S)
# a clause ends on a full stop or on a semicolon: the note uses both to hang a
# second statement off the first one
CLAUSE_END = re.compile(r"[.;](?=\s|$)")
ENTITY = re.compile(r"&#?\w+$")   # the ";" that closes &amp; ends no clause
LONG_CELL = 100   # past this a cell reads as a paragraph, not a cell
MIN_HEAD = 30     # so an abbreviation cannot pass for a clause end
TAG = re.compile(r"<(/?)(\w+)[^>]*>")


def _balanced(html: str) -> bool:
    """True when every tag opened in the fragment is closed inside it."""
    depth = {}
    for close, name in TAG.findall(html):
        depth[name] = depth.get(name, 0) + (-1 if close else 1)
    return not any(depth.values())


def first_clause(inner: str) -> str:
    """The opening clause of a cell, when cutting there leaves valid markup.

    The tab says of each block and each document what it holds and what it is
    worth, and the note said it at the length of a paragraph.  The opening
    clause is the answer; the rest is the detail behind it, which belongs to
    whoever opens the file.  A cell whose first clause cannot be cut free of
    its markup is left whole rather than broken, and a clause cut at its
    semicolon is closed like the sentence it becomes.
    """
    for m in CLAUSE_END.finditer(inner):
        if ENTITY.search(inner[:m.start()]):
            continue
        head = inner[:m.end()]
        if len(N.text(head)) >= MIN_HEAD and _balanced(head):
            return head[:m.start()] + "." + head[m.end():]
    return inner


def shorten_cells(html: str) -> str:
    """Reduce the cells that run to a paragraph to their opening sentence."""
    def one(m):
        if len(N.text(m.group(2))) <= LONG_CELL:
            return m.group(0)
        return m.group(1) + first_clause(m.group(2)) + m.group(3)
    return CELL.sub(one, html)


# The Missing column says what is not there.  These cells also said what to do
# about the gap, how it could be closed, or how the note rated the source it
# came from; each is reduced to the gap itself, keyed on a phrase unique to the
# cell.  An empty replacement empties the cell, for a block that misses nothing.
MISSING = [
    ("A decision to make",
     "No representative days built on recent profiles."),
    ("Retirement dates to be confirmed", "Retirement dates unconfirmed."),
    ("to add as a scenario", "CCDR climate drift not integrated."),
    ("to be generated (Renewables.ninja", "TKM and AFG: no profile."),
    ("outside the Mercados scope",
     "AFG and PAK links: outside the Mercados scope, 2020 model values dated "
     "2017-2030."),
    ("best-documented", ""),
    ("the comparison holds only",
     "PLEXOS covers neither Afghanistan nor Pakistan."),
]


def missing_only(html: str) -> str:
    """Keep the gap in each Missing cell, drop what the note did with it."""
    def one(m):
        text = N.text(m.group(2))
        for marker, gap in MISSING:
            if marker in text:
                return m.group(1) + gap + m.group(3)
        return m.group(0)
    return CELL.sub(one, html)


# The table lists the blocks the model reads and where they come from.  The
# contract row named a document nobody holds: the PPA workbook is a request, not
# a source, and the contracted trade tables the model runs on are rebuilt from
# the 2020 model.  A row is dropped by the parameter it names, so the rule
# survives a rewording of the cells around it.
DROP_PARAMS = ["pContract"]
PARAM_ROW = "<td><code>%s</code></td>"


def drop_param_rows(html: str) -> str:
    """Drop the assessment rows of the parameters the brief does not carry."""
    for name in DROP_PARAMS:
        cell = PARAM_ROW % name
        while True:
            k = html.find(cell)
            if k < 0:
                break
            start = html.rfind("<tr", 0, k)
            end = html.index("</tr>", k) + len("</tr>")
            html = html[:start] + html[end:]
    return html


def tab_assessment(note: str, anchors: dict, names: dict) -> str:
    seg = inner_section(note, ASSESSMENT_SRC)
    seg = re.sub(r"<style[^>]*>.*?</style>", "", seg, flags=re.S)
    # the tab changes number here, and its inline script addresses it by id
    seg = seg.replace("'%s'" % ASSESSMENT_SRC, "'%s'" % TABS[1][0])
    seg = drop_epm_status(seg)
    seg = drop_paths(drop_missing_rows(drop_callouts(drop_lead(seg))))
    seg = clean(seg)   # English, unbolded, and on the brief palette
    for stale, fresh in STALE_PROSE:
        seg = seg.replace(stale, fresh)
    for pat, fresh in BYLINES:
        seg = pat.sub(fresh, seg)
    seg = missing_only(plain_gaps(rename_heads(shorten_cells(seg))))
    seg = drop_param_rows(seg)
    for title in DROP_BLOCKS:
        seg = drop_heading(seg, title)
    seg = reorder(seg, ASSESSMENT_ORDER, DROP_BLOCKS)
    seg = invert_id_column(seg, anchors, names)
    return '<section class="tab" id="t2">%s</section>' % seg


# -- page --------------------------------------------------------------------

RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
DROPPED_TABS = re.compile(r"#t[346]\b")


def rescope(css: str) -> str:
    """Keep the note rules the brief still needs, under the tab ids it uses.

    The note carried six tabs; the brief carries three, and only its context and
    assessment tabs survive.  Rules written for the tabs that were dropped are
    dropped with them, and those written for the assessment tab follow it to its
    new id, so nothing depends on remembering which tab was which.
    """
    out, pos = [], 0
    for m in RULE.finditer(css):
        if DROPPED_TABS.search(m.group(1)):
            out.append(css[pos:m.start()])
            pos = m.end()
    out.append(css[pos:])
    return "".join(out).replace("#" + ASSESSMENT_SRC, "#" + TABS[1][0])


def scope_css(css: str, prefix: str, drop=("body",)) -> str:
    """Rewrite a stylesheet so every rule applies inside one element only."""
    out = []
    for m in RULE.finditer(css):
        sels = [s.strip() for s in m.group(1).split(",") if s.strip()]
        sels = [s for s in sels if s not in drop]
        if not sels:
            continue
        out.append("%s{%s}" % (",".join("%s %s" % (prefix, s) for s in sels),
                               m.group(2).strip()))
    return "\n".join(out)


# A label set in capitals by the stylesheet reads as shouting on a page this
# dense, and the brief carries three of them for every one the note had. They
# are flattened in one pass over the finished sheet rather than rule by rule,
# so a rule added later cannot bring the shouting back. Capitals written into
# the markup are left alone: those are country names on maps and acronyms.
BLOCK = re.compile(r"\{([^{}]*)\}")
CAPS = re.compile(r"\s*text-transform\s*:\s*uppercase\s*;?", re.I)
TRACK = re.compile(r"\s*letter-spacing\s*:[^;}]*;?", re.I)


def flatten_caps(css: str) -> str:
    """Drop every uppercase transform, and the tracking that went with it.

    Letter spacing is only ever removed inside a block that was setting
    capitals: it is there to make capitals breathe, and it reads as a defect
    once the same words are in sentence case.
    """
    def one(m):
        body = m.group(1)
        if not CAPS.search(body):
            return m.group(0)
        return "{%s}" % TRACK.sub("", CAPS.sub("", body)).strip().strip(";")

    return BLOCK.sub(one, css)


def stylesheet(note: str) -> str:
    """The note stylesheets, rescoped, plus what the brief changes about it."""
    base = "\n".join(rescope(m.group(1)) for m in
                     re.finditer(r"<style[^>]*>(.*?)</style>", note, re.S))
    over = """
/* --- brief overrides ------------------------------------------------- */
.l-fr{display:none}
/* The special boundaries carry no vector-effect and no colour of their own,
   deliberately. A non-scaling stroke held them at a full screen pixel while
   every outline beside them scaled to a fraction of one; drawn in the region
   grey they were darker again than the pale neighbours most of them run
   between. They take the world border style in maps.py now, and scale with
   the rest: only the dash pattern sets them apart. */
.mapcap.disc{font-size:11px;color:#8a857c;font-style:italic;margin-top:4px}

/* Key figures and the capacity mix, read together above the map. */
.headrow{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(272px,1fr);
    gap:20px;align-items:start;margin:14px 0 8px}
.headrow .kpirow,.headrow .stats{grid-template-columns:1fr 1fr;margin:0}
.kcred{margin-top:7px;line-height:1.45}
.hr-mix{background:var(--paper);border:1px solid #e6ded0;border-radius:10px;
    padding:12px 14px}
.hr-t{font:600 11px/1.2 -apple-system,Segoe UI,sans-serif;color:#6f6a61;
    text-transform:uppercase;letter-spacing:.06em;margin-bottom:9px}
.hr-mix .donutwrap{gap:15px;flex-wrap:nowrap}
.hr-mix .donut{width:124px;height:124px;flex:0 0 auto}
.hr-mix .dleg{flex:1 1 auto;min-width:0;font-size:11.5px;gap:4px}
@media(max-width:860px){.headrow{grid-template-columns:1fr}}

/* The frame is the drawing.  The note capped a map's height, which letterboxed
   the tall regional frame inside a box it could not fill; the viewBox is fitted
   to what was actually drawn instead (see fitFrame) and the box follows it.
   The legend stands in a column beside the map, as a list of keys. */
.imap-box{display:flex;gap:18px;align-items:flex-start}
.imap-main{flex:1 1 auto;min-width:0}
.imap-side{flex:0 0 204px}
.imap-wrap svg.imap{max-height:none}
.imap-btns{align-items:center}
.psz-w{display:inline-flex;align-items:center;gap:6px;margin-left:auto}
.psz-l{font:11px/1 -apple-system,Segoe UI,sans-serif;color:#8a857c;
    text-transform:uppercase;letter-spacing:.06em}
.psz{width:94px;accent-color:#5389AE}
#t1 .imap-side .imap-legend{margin-top:0;gap:13px}
#t1 .imap-side .lgrow{flex-direction:column;gap:6px}
@media(max-width:860px){.imap-box{flex-direction:column}
  .imap-side{flex:1 1 auto;width:100%}
  #t1 .imap-side .lgrow{flex-direction:row;flex-wrap:wrap}}

/* Map lettering.  The note's rules are written at svg.imap, so an override has
   to be too.  Sizes are one value each: the map script normalises them against
   a 1600-unit frame, so the same number lands the same size on every map.
   River names are set the way the corridor map sets them -- light, italic, no
   halo -- and nothing carries a halo unless it sits on top of a drawing. */
svg.imap .rl{font:italic 400 16px/1 Georgia,'Times New Roman',serif;
    fill:#6E9AC4;stroke:none;letter-spacing:.05em}
svg.imap .rivers polyline{stroke:#a8c6de;stroke-opacity:.55}
/* plant names come truncated to 24 characters and pile up on each other:
   the plants keep their dot and their tooltip, the tables keep the names */
svg.imap .kl,svg.imap .klabs{display:none}
svg.imap .pl{fill-opacity:.88}
svg.imap .zl{font:italic 400 27px/1 Georgia,serif;fill:#a9a08c;
    paint-order:stroke;stroke:#fbf9f3;stroke-width:2.5px;letter-spacing:.03em}
/* the country name, set quietly into the background the donuts sit on */
svg.imap .nlab{font:600 26px/1 -apple-system,Segoe UI,sans-serif;fill:#b8b2a6;
    letter-spacing:.16em;stroke:none}
svg.imap .ilb text{font:600 26px/1 -apple-system,Segoe UI,sans-serif;
    letter-spacing:.01em}
svg.imap .xa{pointer-events:none}
/* a donut is drawn to the size of the country it stands for, and its number is
   written to the size of the donut: the size must come from the drawing, so no
   font-size is set here */
svg.imap .donut-v{font-family:-apple-system,Segoe UI,sans-serif;font-weight:700;
    fill:#4a4a4a;paint-order:stroke;stroke:#ffffff;stroke-width:3px}
/* the summed regional donut reads with them, so it takes the same grey */
.hr-mix .dc-v{fill:#4a4a4a}
#t3 a.yr{color:#6b6b6b;text-decoration:none}
#t3 a.yr:hover{text-decoration:underline}
/* The sources page these tables come from is wider than this one.  Fixed
   column shares sized there leave a parameter name or a source key, neither of
   which can be broken, running past its column and over the next one; here the
   columns take the width their content needs and the table scrolls instead. */
#t3 .matrix{table-layout:auto}
#t3 .matrix th.cc,#t3 .matrix td.cc{width:auto;padding:5px 7px}
#t3 .tblwrap{margin:12px 0 20px}
#t3 .tblwrap table{margin:0}
#t3 .detail td:nth-child(3),#t3 .detail td.nt{min-width:170px}

/* Two openings, of unequal weight.  The notice on how the page is made is a
   caveat, so it is set where a caveat belongs: hard against the rule under the
   tabs, on the right, small and italic in the grey of the footer.  Where to
   go beyond the page is something the reader has to act on, so it sits in a
   light frame on the tint the page already uses for code, a step darker and
   larger than the caveat, with an edge marking it as the thing to see. */
.tab .aidisc{margin:-20px 0 14px;text-align:right;color:var(--faint);
    font-size:.67rem;font-style:italic;line-height:1.5}
.tab .topnote{margin:0 0 22px;padding:10px 13px;background:var(--code);
    border:1px solid var(--line);border-left:3px solid var(--blue);
    border-radius:5px}
.tab .topnote .where{margin:0;color:var(--ink);font-size:.82rem;
    line-height:1.55}

/* --- tab IV: the reduction, scored ------------------------------------ */
#t4 .kpirow{grid-template-columns:repeat(4,1fr)}
/* four figures rather than the two the regional pages carry: the type comes
   down a step so a card reads as one line beside its neighbour */
#t4 .kpi{padding:10px 12px}
#t4 .kpi-v{font-size:1.1rem;letter-spacing:-.3px}
#t4 .kpi-l{font-size:11.5px;margin-top:4px}
#t4 .subh{font:600 12px/1.35 -apple-system,Segoe UI,sans-serif;color:#41535F;
    margin:18px 0 4px}
#t4 .skkey{display:flex;gap:16px;font:11px/1 -apple-system,Segoe UI,sans-serif;
    color:#6f6a61;margin:6px 0 2px}
#t4 .skkey i{width:13px;height:3px;display:inline-block;border-radius:2px;
    margin-right:5px;vertical-align:middle}
#t4 .skrow{display:grid;gap:12px;margin:10px 0 6px;
    grid-template-columns:repeat(auto-fill,minmax(198px,1fr))}
#t4 .skc{background:var(--paper);border:1px solid #e6ded0;border-radius:9px;
    padding:9px 10px 8px}
#t4 .skt{display:flex;justify-content:space-between;align-items:baseline;
    gap:8px;font:600 12px/1.2 -apple-system,Segoe UI,sans-serif;color:#2b2926;
    margin-bottom:3px}
#t4 .sksub{font-weight:400;color:#a9a295;font-size:10.5px}
#t4 .sk{display:block;width:100%;height:auto}
#t4 .skcap{font:10.5px/1.3 -apple-system,Segoe UI,sans-serif;color:#6f6a61;
    margin-top:2px;font-variant-numeric:tabular-nums}
#t4 table td{font-variant-numeric:tabular-nums}
#t4 .rd .rdd{display:block;font-weight:600}
#t4 .rd .rdk{font-size:10.5px;color:#948f84}
#t4 .fam{display:inline-block;font:600 11px/1.55 -apple-system,Segoe UI,
    sans-serif;padding:1px 8px;border-radius:99px}
#t4 .f-value{background:var(--blue-bg);color:#3a6ea5}
#t4 .f-shape{background:#f3ecf8;color:#7048b6}
#t4 .f-timing{background:#fbf1de;color:#9a6414}
#t4 .f-verdict{background:#f1efe9;color:#6f6a61}
/* the four chips glossed on one line, so each card needs no preamble */
#t4 .deflead{display:grid;gap:6px 18px;margin:10px 0 2px;
    grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}
#t4 .dfi{display:flex;gap:8px;align-items:baseline;
    font:12px/1.45 -apple-system,Segoe UI,sans-serif;color:#6f6a61}
#t4 .dfi .fam{flex:none}
/* the metrics, defined once each in a box of their own: name and family on the
   first line, what was divided by what on the second, and the threshold last */
#t4 .defs{display:grid;gap:12px;margin:10px 0 4px;
    grid-template-columns:repeat(auto-fill,minmax(290px,1fr))}
/* six cards, held to three columns so the grid always closes on a full row */
@media(min-width:960px){#t4 .defs{grid-template-columns:repeat(3,1fr)}}
#t4 .def{background:var(--paper);border:1px solid #e6ded0;border-radius:10px;
    padding:12px 14px 11px;display:flex;flex-direction:column}
#t4 .deft{display:flex;justify-content:space-between;align-items:center;
    gap:10px;font:700 12.5px/1.25 -apple-system,Segoe UI,sans-serif;
    color:#2b2926}
#t4 .deff{margin:8px 0 8px;padding:7px 9px;border-radius:6px;background:#f4f2ed;
    font:11.5px/1.5 'SF Mono',Menlo,Consolas,monospace;color:#41535F}
#t4 .defx{font:12.5px/1.5 -apple-system,Segoe UI,sans-serif;color:#4a463f;
    margin-bottom:9px}
/* the threshold sits on the floor of its box, so a row of them lines up */
#t4 .defn{margin-top:auto;padding-top:9px;border-top:1px solid #f0ebe1;
    font:11px/1.45 -apple-system,Segoe UI,sans-serif;color:#948f84}
/* the two methods read against each other: same row, one column each, and the
   column that does not exist yet tinted so the eye never confuses the two */
#t4 table.mth{table-layout:fixed;margin:10px 0 6px}
/* six long columns of prose: the type is set a size below the tab's own so
   the three ages of the model fit side by side without the eye travelling */
#t4 table.mth th{vertical-align:bottom;text-transform:none;letter-spacing:0;
    font-size:11px;padding-left:9px;padding-right:9px}
#t4 table.mth td{vertical-align:top;font-size:11.5px;line-height:1.45;
    padding:7px 9px}
#t4 table.mth .mthl{font-weight:700;color:#2b2926}
/* a fixed layout reads its widths off the first row alone, so the label column
   is sized on the empty header cell above the labels and not on the labels */
#t4 table.mth th:first-child{width:84px}
/* a row is as tall as its longest cell, so width is worth giving to the two
   columns that carry the argument: the label needs none of it, and the 2020
   column is the shortest read of the three */
#t4 table.mth th.past,#t4 table.mth td.past{width:21%}
/* three ages of the model read left to right: the one that is gone is greyed,
   the one that does not exist yet is tinted, the present is plain paper */
#t4 table.mth th.past,#t4 table.mth td.past{background:#faf8f4;color:#6f6a61;
    box-shadow:inset 2px 0 0 #ece4d6}
#t4 table.mth th.past{color:#8a8478;font-weight:700}
#t4 table.mth th.want,#t4 table.mth td.want{background:var(--blue-bg);
    box-shadow:inset 2px 0 0 #cfe0ee}
#t4 table.mth th.want{color:#3a6ea5;font-weight:700;white-space:normal;
    line-height:1.35}
#t4 p.mlead{font:12.5px/1.55 -apple-system,Segoe UI,sans-serif;color:#4a463f;
    margin:6px 0 0}
#t4 p.warn{font:12.5px/1.55 -apple-system,Segoe UI,sans-serif;color:#6f6a61;
    border-left:2px solid #e0d6c4;padding:1px 0 1px 11px;margin:10px 0 2px}
#t4 .lvl{font-weight:700}
#t4 .chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 16px}
#t4 .chip{background:#fbfaf7;border:1px solid #e6ded0;border-radius:99px;
    padding:3px 10px;font:11.5px/1.4 -apple-system,Segoe UI,sans-serif}
#t4 .cc2{color:#a9a295;margin-left:6px}
@media(max-width:860px){#t4 .kpirow{grid-template-columns:1fr 1fr}}
"""
    # tab III is the DATA_SOURCES page: it keeps that page's own look, confined
    # to its own tab so the note styles are left alone.
    return flatten_caps(base + over
                        + scope_css(SRC.D.CSS, "#" + TABS[2][0]))


# Hiding a pane with CSS still leaves it in the document: it is printed, it is
# picked up by a select-all, and find-in-page walks straight into it.  The
# sub-tabs therefore keep the panes out of the document altogether, so the only
# one that exists is the one being read.  Panes are detached and re-attached,
# never rebuilt, so the map handlers bound at load survive the round trip.
ONE_PANE = """
(function(){
  var first=document.querySelector('#t1 .subpane');
  if(!first) return;
  var box=first.parentNode, kept={}, shown=null;
  document.querySelectorAll('#t1 .subpane').forEach(function(p){
    kept[p.id]=p;
    if(p.classList.contains('active')) shown=p.id; else box.removeChild(p);
  });
  showSub=function(id){
    var p=kept['sp-'+id]; if(!p) return;
    if(shown && shown!==p.id){
      kept[shown].classList.remove('active'); box.removeChild(kept[shown]);
    }
    if(!p.parentNode) box.appendChild(p);
    p.classList.add('active'); shown=p.id;
    if(window.wireMaps) wireMaps();
    document.querySelectorAll('#t1 .subtab').forEach(function(b){
      if(b.dataset.sub===id) b.classList.add('active');
      else b.classList.remove('active');
    });
  };
})();
"""


# The note wires each map once, at load, over the whole document.  The brief
# keeps only the pane on show in the document, so a map is wired the moment its
# pane is put back -- and only then can it be measured, because an element that
# is not in the document has no size.  The loop is therefore named, made safe to
# call twice, and called again from showSub.
WIRE_OPEN = "document.querySelectorAll('svg.imap').forEach(function(svg){"

WIRE_HEAD = """window.wireMaps=function(){
  document.querySelectorAll('svg.imap:not([data-wired])').forEach(function(svg){
    if(!svg.getClientRects().length) return;  // hidden: wire it once it shows
    svg.setAttribute('data-wired','1');
    fitLabels(svg);
    fitFrame(svg);
    plantSizer(svg);"""

WIRE_TAIL = "  });\n})();\n/* tab1v2js-end */"

# The declutter pass runs last, over every map on show.  The note sizes its
# lettering at the end of wiring a map, so a pass made earlier would be pushing
# labels around at sizes they do not end up being drawn at.
WIRE_CLOSE = ("  });\n"
              "  document.querySelectorAll("
              "'svg.imap:not([data-tidied]), .mapfig svg:not([data-tidied])')\n"
              "    .forEach(function(s){\n"
              "      if(!s.getClientRects().length) return;\n"
              "      s.setAttribute('data-tidied','1');\n"
              "      declutter(s);\n"
              "    });\n"
              "};\nwireMaps();\n})();\n")

# Fit the frame to the drawing, and size the plant dots.
#
# The note's viewBoxes are the frames its projection was fitted in, not the
# frames its drawings ended up filling: the regional map leaves empty bands top
# and bottom, and a country map spills past its edge and is clipped.  Both are
# the same fix -- ask the browser what was actually drawn and make that the
# viewBox -- and it can only be asked once the map is on screen.
WIRE_FIT = """
(function(){
  window.fitFrame=function(svg){
    var bb;
    try{bb=svg.getBBox();}catch(e){return;}
    if(!bb||!(bb.width>0)||!(bb.height>0))return;
    var pad=Math.max(bb.width,bb.height)*0.01;
    svg.setAttribute('viewBox',[(bb.x-pad).toFixed(1),(bb.y-pad).toFixed(1),
      (bb.width+2*pad).toFixed(1),(bb.height+2*pad).toFixed(1)].join(' '));
  };
  /* A project label is a white box with a line of text in it.  The note sized
     those boxes for its own smaller type; the brief sets the text larger so it
     can be read at map scale, and the text ran out of the box.  The box is
     redrawn around the text the browser actually laid out, keeping the point
     the note centred it on, so the label still marks the same place. */
  window.fitLabels=function(svg){
    svg.querySelectorAll('g.ilb').forEach(function(g){
      var t=g.querySelector('text'), r=g.querySelector('rect');
      if(!t||!r) return;
      /* a label the note holds back until the map is zoomed in is not laid out
         yet, and an unlaid element has no box: show it long enough to measure,
         then put it back the way it was */
      var was=g.style.display; g.style.display='inline';
      var b;
      try{b=t.getBBox();}catch(e){b=null;}
      g.style.display=was;
      if(!b||!(b.width>0)) return;
      var px=b.height*0.45, py=b.height*0.30, h=b.height+2*py;
      r.setAttribute('x',(b.x-px).toFixed(1));
      r.setAttribute('y',(b.y-py).toFixed(1));
      r.setAttribute('width',(b.width+2*px).toFixed(1));
      r.setAttribute('height',h.toFixed(1));
      r.setAttribute('rx',(h*0.28).toFixed(1));
    });
  };
  /* Things set on top of each other.  What gives way is the background: the
     river names, set in italic, and the country names, set in capitals.  They
     are slid along y until clear of whatever they were sitting on -- another
     name, a capacity ring, or one of the project label boxes, which may itself
     be slid off a ring.  A label that already carries a transform keeps it:
     the slide is composed in front of it rather than written over it.

     Everything is measured in screen pixels.  A map nests its lettering in
     groups of its own, so two labels' own coordinates are not comparable, and
     comparing them was why names left sitting on each other read as clear. */
  window.declutter=function(svg){
    var items=[], queue=[];
    function add(el,movable){ queue.push([el,movable]); }
    function measure(el,movable){
      /* a map carries lettering it does not show -- plant names, and the
         labels held back until it is zoomed in -- and an element that is not
         drawn has no box on screen, so it drops out here */
      var r=el.getBoundingClientRect();
      if(!(r.width>0.5 && r.height>0.5)) return;
      /* the shift is written in front of whatever transform the label already
         carries, so it lands in the parent's units: a river name is set at an
         angle, and its own matrix would turn the shift with it */
      var p=el.parentNode, m=p&&p.getScreenCTM?p.getScreenCTM():null;
      var k=m?Math.sqrt(m.a*m.a+m.b*m.b):1;
      items.push({el:el, move:movable, dx:0, dy:0,
                  x:r.left, y:r.top, w:r.width, h:r.height,
                  tr:el.__tr0, k:k||1});
    }
    svg.querySelectorAll('g.mixc').forEach(function(g){ add(g,false); });
    svg.querySelectorAll('g.ilb').forEach(function(g){ add(g,true); });
    svg.querySelectorAll('text').forEach(function(t){
      if(t.closest('g.ilb')||t.closest('g.mixc')) return;
      var s=(t.textContent||'').trim();
      add(t, getComputedStyle(t).fontStyle==='italic' ||
             (s.length>3 && s===s.toUpperCase() && /[A-Z]/.test(s)));
    });
    /* a rerun, after the window was resized, has to read the map as its
       author drew it: every shift the last pass wrote is taken off before a
       single box is measured, or the labels walk further at every resize */
    queue.forEach(function(q){
      var el=q[0];
      if(el.__tr0===undefined) el.__tr0=el.getAttribute('transform')||'';
      if(el.__tr0) el.setAttribute('transform',el.__tr0);
      else el.removeAttribute('transform');
    });
    queue.forEach(function(q){ measure(q[0],q[1]); });
    /* a label wants air around it, not merely a box that misses the next one
       by a hair, so it is grown by this much on every side before anything is
       compared: clear means clear by GAP */
    var GAP=4;
    function free(i,dx,dy){
      var a=items[i], ax=a.x+dx-GAP, ay=a.y+dy-GAP;
      var aw=a.w+2*GAP, ah=a.h+2*GAP;
      for(var j=0;j<items.length;j++){
        if(j===i) continue;
        var b=items[j], bx=b.x+b.dx, by=b.y+b.dy;
        if(Math.min(ax+aw,bx+b.w)-Math.max(ax,bx)>0.5 &&
           Math.min(ay+ah,by+b.h)-Math.max(ay,by)>0.5) return false;
      }
      return true;
    }
    /* the nearest clear spot, searched outwards from where the label was
       drawn: a shift that only trades one collision for another is no shift,
       so a label with nowhere to go stays where the map's author put it */
    var limit=svg.getBoundingClientRect().height*0.12;
    var WAY=[[0,-1],[0,1],[-1,0],[1,0],
             [-0.7,-0.7],[0.7,-0.7],[-0.7,0.7],[0.7,0.7]];
    for(var pass=0; pass<3; pass++){
      var moved=false;
      for(var i=0;i<items.length;i++){
        var it=items[i];
        if(!it.move || free(i,it.dx,it.dy)) continue;
        var spot=null;
        for(var rad=4; rad<=limit && !spot; rad+=4)
          for(var w=0; w<WAY.length && !spot; w++)
            if(free(i,WAY[w][0]*rad,WAY[w][1]*rad))
              spot=[WAY[w][0]*rad,WAY[w][1]*rad];
        if(spot){ it.dx=spot[0]; it.dy=spot[1]; moved=true; }
      }
      if(!moved) break;
    }
    items.forEach(function(it){
      if(it.dx||it.dy) it.el.setAttribute('transform',
        'translate('+(it.dx/it.k).toFixed(2)+','+(it.dy/it.k).toFixed(2)+') '
        +it.tr);
    });
  };
  window.plantSizer=function(svg){
    var box=svg.closest('.imap-box'); if(!box)return;
    var slider=box.querySelector('.psz'); if(!slider)return;
    var dots=svg.querySelectorAll('circle.pl');
    if(!dots.length){var w=slider.parentNode;
      if(w&&w.parentNode)w.parentNode.removeChild(w); return;}
    dots.forEach(function(c){c.__r=parseFloat(c.getAttribute('r'))||2;});
    slider.addEventListener('input',function(){
      var k=parseFloat(slider.value)||1;
      dots.forEach(function(c){c.setAttribute('r',(c.__r*k).toFixed(2));});
    });
  };
  /* Labels are placed against the map at the size it is drawn on screen, so a
     resize voids the placement of every one of them. They are laid out again
     once the resizing has stopped, on the maps that are actually showing. */
  var redo;
  window.addEventListener('resize',function(){
    clearTimeout(redo);
    redo=setTimeout(function(){
      document.querySelectorAll('svg.imap, .mapfig svg').forEach(function(s){
        if(!s.getClientRects().length) return;
        declutter(s);
      });
    },200);
  });
})();
"""


def script(note: str) -> str:
    """The note behaviour, minus the language toggle the brief does not have."""
    blocks = re.findall(r"<script[^>]*>(.*?)</script>", note, re.S)
    js = [b for b in blocks if "showTab" in b][0]
    js = re.sub(r"function setLang\(l\)\{.*?\n\}", "", js, flags=re.S)
    if js.count(WIRE_OPEN) != 1 or js.count(WIRE_TAIL) != 1:
        raise SystemExit("the note's map loop moved: build.py must follow it")
    js = js.replace(WIRE_OPEN, WIRE_HEAD).replace(WIRE_TAIL, WIRE_CLOSE)
    return WIRE_FIT + js + ONE_PANE


# -- em dashes ---------------------------------------------------------------
# The note uses one mark for three jobs, and a page this long reads as machine
# written when the same dash separates a heading from its content, opens an
# aside, and stands in for an empty cell. They are told apart here rather than
# swapped one for one: a cell that holds nothing but a dash keeps it, an aside
# closed by a second dash becomes a parenthesis, and a lone dash becomes a
# colon or a comma depending on whether what follows opens a statement or
# carries the sentence on. The pass runs on the finished document and only
# inside text, so plant names and other attribute values are never touched.
DASH = "\u2014"
MDASH = "&mdash;"
SCRIPTS = re.compile(r"<(script|style)\b.*?</\1>", re.I | re.S)
TEXTNODE = re.compile(r">([^<]*)<")
WORD = re.compile(r"[A-Za-z]+")

# A dash followed by one of these is holding a sentence together, not opening
# something new, and a comma is what it was standing in for.
CARRY = {"and", "but", "or", "nor", "yet", "so", "hence", "thus", "while",
         "which", "though", "although", "despite", "including", "with",
         "without", "plus", "rather", "then", "even", "as", "in", "for"}


def _dash_text(t: str) -> str:
    """One text node, with each dash read for the job it is doing."""
    s = t.replace(MDASH, DASH)
    if DASH not in s or s.strip() == DASH:
        return t
    cut = s.split(DASH)
    if len(cut) == 3 and "." not in cut[1]:
        # An aside reads as a parenthesis, but only where the sentence has no
        # parenthesis of its own to nest inside or to sit against: two brackets
        # in a row, or one inside another, read worse than the dash did.
        if "(" not in cut[1] and not cut[0].rstrip().endswith(")"):
            return "%s(%s)%s" % (cut[0], cut[1].strip(), cut[2])
        return "%s, %s, %s" % (cut[0].rstrip(), cut[1].strip(), cut[2].lstrip())
    out, i = [], 0
    for m in re.finditer(DASH, s):
        w = WORD.search(s[m.end():])
        head = s[i:m.start()].rstrip()
        # One colon to a sentence: where the rest of it already announces
        # something, this dash was holding the sentence together instead.
        rest = s[m.end():].split(".")[0]
        carry = ((w and w.group(0).lower() in CARRY)
                 or head.endswith(":") or ":" in rest)
        out.append(head + ("," if carry else ":"))
        i = m.end()
    out.append(s[i:])
    return "".join(out)


def _dash_outside(s: str) -> str:
    return TEXTNODE.sub(lambda m: ">" + _dash_text(m.group(1)) + "<", s)


def dedash(html: str) -> str:
    """The same pass over the whole document, leaving script and style alone."""
    out, pos = [], 0
    for blk in SCRIPTS.finditer(html):
        out.append(_dash_outside(html[pos:blk.start()]))
        out.append(blk.group(0))
        pos = blk.end()
    out.append(_dash_outside(html[pos:]))
    return "".join(out)


# Every tab opens on the same notice: how the page is produced is read before
# what it says, not after it.  It is added here, once, on the finished page
# rather than in each of the three modules that build a tab, so a tab added
# later carries it without anyone remembering to write it again.
DISCLAIMER = ('<p class="aidisc">The production of this page includes AI '
              'processes. Double-checking the sources cited is recommended.</p>')
# Where to go beyond the page, said on every tab rather than on the first one
# only: a reader who opens the brief on tab III is the one who needs it most.
EPM_VIEW = "https://epm-data-explorer.vercel.app"
WHERE = ('<p class="where">Open data can be visualized and downloaded on the '
         '<a href="%s">Regional Power Explorer</a>. Model data can be '
         'explored in <a href="%s">EPM View</a> (a World Bank address is '
         'required).</p>' % (EXPLORER, EPM_VIEW))
TAB_OPEN = re.compile(r'<section class="tab[^"]*" id="t\d+">')


TOPNOTE = DISCLAIMER + '<div class="topnote">%s</div>' % WHERE


def disclaim(html: str) -> str:
    """Open every tab on the notice, then on where to go beyond the page."""
    return TAB_OPEN.sub(lambda m: m.group(0) + TOPNOTE, html)


def page(note: str, reworked: dict, legends: dict, figures: dict,
         tab3: str, tab4: str,
         anchors: dict, names: dict) -> str:
    nav = "".join('<button class="%s" data-tab="%s">%s</button>'
                  % ("active" if i == 0 else "", tid, label)
                  for i, (tid, label) in enumerate(TABS))
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>CASA model: context and data</title>\n<style>%s</style>\n</head>\n'
            '<body class="lang-en">\n'
            '<div class="wrap">\n'
            '<h1>CASA model: context and data</h1>\n'
            '<nav class="tabs">%s</nav>\n%s\n%s\n%s\n%s\n'
            '<div class="footer">Boundaries: World Bank official boundaries '
            '(Data Catalog dataset 0038272, CC BY 4.0). Grid: OpenStreetMap. '
            'Plants: Global Energy Monitor. Generated by '
            '<code>tools/casa_brief</code>, %s.</div>\n'
            "</div>\n"
            '<div id="cmaptip"></div>\n<script>%s</script>\n</body>\n</html>\n'
            % (stylesheet(note), nav,
               tab_context(note, reworked, legends, figures),
               tab_assessment(note, anchors, names), tab3, tab4,
               date.today().isoformat(), script(note)))


# The note argued its case; the brief states what is there and what is not.
# These are the sentences where it argued: a superlative, an intensifier, or a
# judgement on a source standing in for the fact about it.  Each is replaced by
# the fact it was written around.  The pass runs on the finished page, after
# the cells have been cut back, so a sentence is matched as the reader sees it.
PLAIN = [
    ("AFG: no quantified projection anywhere.",
     "AFG: no projection."),
    ("No recent source gives observed outage rates. It stays an expert "
     "assumption in every case.",
     "No source for observed outage rates: assumed in all countries."),
    ("No recent source, for any country.",
     "No recent source for any country."),
    ("Reconnected since ~2018 after the 2009 cut. Key for CASA-1000 routing.",
     "Reconnected since ~2018 after the 2009 cut."),
    ("Four structural findings: fleet and renewable profiles are publicly "
     "covered everywhere; the hourly demand profile is covered nowhere, except "
     "two Kazakh weeks from 2015; transfer capacities and trade prices are "
     "published by no source at all; Pakistan is the only country where a "
     "single public document covers almost the whole column.",
     "Public coverage: fleet and renewable profiles for all seven countries; "
     "hourly demand profile for two Kazakh weeks in 2015 only; no public "
     "source for transfer capacities or trade prices; for Pakistan, the IGCEP "
     "covers most of the column."),
]


def plainly(html: str) -> str:
    """Replace the sentences that argue with the facts they were built on."""
    for argued, stated in PLAIN:
        html = html.replace(argued, stated)
    return html


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--note", required=True)
    ap.add_argument("--countries", required=True)
    ap.add_argument("--boundaries", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--deployment", required=True)
    ap.add_argument("--figures",
                    help="folder of the public country series "
                         "(supply/, access.json)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    note = N.read(args.note)

    import fit_map_projection as F
    legends = {k: L.translate(L.retint(v))
               for k, v in legends_in(note, F).items()}
    reworked = {}
    for key, _vb, svg in F.maps_in(note):
        new = MAPS.swap_boundaries(svg, key, args.countries, args.boundaries)
        reworked[key] = MAPS.donuts(new) if key == "sp-REG#1" else new
    reworked["sp-REG#1"] = MAPS.link_ink(MAPS.fold_synchronous(
        reworked["sp-REG#1"], reworked["sp-REG#2"], args.countries))
    # one language and one palette across every map, legends included
    reworked = {k: L.retint(L.translate(MAPS.settle_names(MAPS.polish(v))))
                for k, v in reworked.items()}

    tab3, anchors, names = SRC.tab(args.config, args.report, args.deployment)
    tab4 = CAL.tab(args.config, args.deployment, args.countries)

    figures = FIG.load(args.figures, COUNTRIES)
    html = disclaim(plainly(dedash(page(note, reworked, legends, figures,
                                        tab3, tab4, anchors, names))))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("Written: %s (%.2f MB)" % (args.out, len(html) / 1e6))


if __name__ == "__main__":
    main()
