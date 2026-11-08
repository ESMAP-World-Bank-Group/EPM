"""Tab III: what the EPM model reads today, resource by resource and country by country.

Everything here is generated from data_build/build_casa.yaml and the report
build.py writes, so the tab cannot drift from what the model actually loads: the
plain-language name, the grading and the vintages all come from the
configuration, and nothing about CASA is written in this file.

The coverage matrix is the entry point: each cell links to the row that explains
what that country has for that resource.
"""
from __future__ import annotations

import os
import re
import sys
from datetime import date

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data_build"))

import docs as D   # noqa: E402

COMMENT_LIMIT = 80     # a comment is a reminder; past this it is a paragraph
SENTENCE = re.compile(r"(?<=[.;]) (?=[A-Z(])")

# Marks of a sentence written for the build log rather than for a reader: a file
# name, a line number, a parameter identifier, a flag set to a value.
JARGON = re.compile(r"\.(?:gms|py|csv|xlsx?|xlsb)\b"
                    r"|:\d"
                    r"|\b[a-z]+[A-Z]\w+"
                    r"|[=<>]")


def summarise(entry: dict) -> str:
    """The comment a row carries: one short plain sentence, or nothing at all.

    A registry entry may state its own ``comment``, and that is what the brief
    shows. Failing that, the opening sentence of the note is used, but only if
    it reads as something a reader can act on: short, and free of file names,
    line numbers and parameter identifiers, which belong in the build notes.
    A note that passes neither test leaves the cell empty rather than being cut
    off mid-word.
    """
    said = (entry.get("comment") or "").strip()
    if said:
        return re.sub(r"\s+", " ", said)
    raw = (entry.get("note") or entry.get("todo") or "").strip()
    if not raw:
        return ""
    raw = D.unshout(re.sub(r"\s+", " ", raw))
    raw = re.sub(r"^(?:PHASE|Phase)\s+\d+[\s,:.\-]*", "", raw)
    first = SENTENCE.split(raw)[0].strip()
    if len(first) > COMMENT_LIMIT or JARGON.search(first):
        return ""
    return first[:1].upper() + first[1:]


def source_label(src: dict, key: str) -> str:
    s = src.get(key) or {}
    return D.h(s.get("name", key))


def scroll(table: str) -> str:
    """Wide tables scroll inside the column, they do not run over it.

    These tables were written for the full-width sources page. On the narrower
    page of the brief a parameter name or a source key that cannot be broken
    runs past its column and over its neighbour, so the table keeps its natural
    column widths and the reader scrolls it, as the other wide tables here do.
    """
    return '<div class="tblwrap">%s</div>' % table


def matrix(res, src, countries, cov, today) -> tuple[str, dict]:
    """The coverage table, every cell a link into the country sections below."""
    a = ['<table class="matrix"><thead><tr><th>Resource</th><th>Name</th>']
    for c in countries:
        a.append('<th class="cc">%s</th>' % D.h(c))
    a.append("</tr></thead><tbody>")
    anchors, group = {}, None
    for e in res:
        if e.get("group") != group:
            group = e.get("group")
            a.append('<tr class="cat-row"><td colspan="%d">%s</td></tr>'
                     % (len(countries) + 2, D.h(group or "unclassified")))
        name = '<code>%s</code>' % D.h(e["resource"])
        got = cov.get(e["resource"])
        if got is None:
            name += ' <span class="muted" title="no geographic key in this file">&dagger;</span>'
        a.append('<tr><td class="res">%s</td><td class="nm">%s</td>'
                 % (name, D.h(e.get("name", ""))))
        anchors[e["resource"]] = D.anchor("%s-%s" % (countries[0], e["resource"]))
        keys = e.get("source") or []
        for c in countries:
            # the same cell as the DATA_SOURCES page: the sources that name this
            # country, then the year of the best of them, over the band colour
            chips = []
            for k in keys:
                s = src.get(k) or {}
                if c in (s.get("covers") or []):
                    tag = D.ACCESS.get(s.get("access", ""), ("", ""))[0]
                    chips.append('<a class="chip %s" href="#%s" title="%s">%s</a>'
                                 % (tag, D.anchor(k), D.h(s.get("name", k)), D.h(k)))
            band, year, _key = D.best_source(keys, src, c, today.year)
            stamp = str(year) if year else ("&mdash;" if band == "none"
                                            else D.h(D.BAND[band][2]))
            mark = ('<span class="mark" title="rows found for this country">'
                    '&bull;</span>') if got and c in got else ""
            body = mark + ("".join(chips) if chips
                           else '<span class="muted">&mdash;</span>')
            body += ('<a class="yr" href="#%s" title="%s">%s</a>'
                     % (D.anchor("%s-%s" % (c, e["resource"])),
                        D.h(D.BAND[band][2]), stamp))
            a.append('<td class="cc b-%s">%s</td>' % (band, body))
        a.append("</tr>")
    a.append("</tbody></table>")
    return "".join(a), anchors


def country_section(c, res, src, cov, today) -> str:
    a = ['<table class="detail"><thead><tr><th>Resource</th><th>Name</th>'
         '<th>What it holds</th><th>Source used here</th><th>Vintage</th>'
         '<th>State</th><th>Comments</th></tr></thead><tbody>']
    group = None
    for e in res:
        if e.get("group") != group:
            group = e.get("group")
            a.append('<tr class="cat-row"><td colspan="7">%s</td></tr>'
                     % D.h(group or "unclassified"))
        band, year, key = D.best_source(e.get("source") or [], src, c, today.year)
        got = cov.get(e["resource"])
        used = (('<a href="#%s">%s</a>' % (D.anchor(key), source_label(src, key)))
                if key else '<span class="muted">&mdash;</span>')
        if got is not None and c not in got:
            used += ' <span class="muted">(no row for %s in the file)</span>' % D.h(c)
        a.append('<tr id="%s"><td class="res"><code>%s</code></td><td class="nm">%s</td>'
                 '<td>%s</td><td>%s</td><td>%s</td>'
                 '<td><span class="grade b-%s">%s</span></td><td class="nt">%s</td></tr>'
                 % (D.anchor("%s-%s" % (c, e["resource"])), D.h(e["resource"]),
                    D.h(e.get("name", "")),
                    D.h(re.sub(r"\s+", " ", e.get("what") or "").strip()),
                    used, str(year) if year else "&mdash;",
                    band, D.h(D.BAND[band][2]), D.h(summarise(e))))
    a.append("</tbody></table>")
    return "".join(a)


def source_list(src, today) -> str:
    a = ['<table class="inv"><thead><tr><th>Source</th><th>Date</th><th>Access</th>'
         '<th>Grade</th><th>Covers</th></tr></thead><tbody>']
    for key in sorted(src, key=lambda k: (D.BAND_ORDER.index(
            D.source_band(src[k], today.year)), k)):
        s = src[key]
        name = D.h(s.get("name", key))
        if s.get("url"):
            name = '<a href="%s">%s</a>' % (D.h(s["url"]), name)
        a.append('<tr id="%s"><td>%s <span class="muted small">(<code>%s</code>)'
                 '</span></td><td>%s</td><td>%s</td><td>%s</td>'
                 '<td class="small">%s</td></tr>'
                 % (D.anchor(key), name, D.h(key),
                    D.h(s.get("date", "")),
                    D.h(D.ACCESS.get(s.get("access", ""), ("", "&mdash;"))[1]),
                    D.h(s.get("grade", "")),
                    ", ".join(D.h(x) for x in (s.get("covers") or []))))
    a.append("</tbody></table>")
    return "".join(a)


def tab(config_path: str, report_path: str, deployment: str,
        source_dir: str = "epm/input/data_casa_2020") -> tuple[str, dict, dict]:
    """Return (tab html, {resource: anchor}, {resource: plain name}).

    The two dictionaries are what the assessment tab needs to name a parameter
    and to point at the row that explains it.
    """
    import json
    with open(report_path, encoding="utf-8") as fh:
        report = json.load(fh)
    src = report.get("sources") or {}
    res = report.get("resources") or []
    zmap = D.perimeter(deployment)
    countries = sorted(set(zmap.values()))
    cov = D.coverage(res, deployment, source_dir, zmap, set(countries))
    today = date.today()

    grid, anchors = matrix(res, src, countries, cov, today)
    names = {e["resource"]: e.get("name", "") for e in res}
    a = ['<section class="tab" id="t3">']
    a.append('<p class="meta">Generated from <code>data_build/build_casa.yaml</code> '
             "and the build report &middot; deployment <code>%s</code> &middot; "
             "%d zones, %d countries &middot; horizon %s</p>"
             % (D.h(os.path.basename(deployment)), len(zmap), len(countries),
                D.horizon(deployment)))
    a.append('<div class="legend">')
    for key in D.BAND_ORDER:
        col, _ink, txt = D.BAND[key]
        a.append('<span><span class="sw" style="background:%s;'
                 'border:1px solid #ddd"></span>%s</span>' % (col, txt))
    a.append("</div>")
    a.append(scroll(grid))

    a.append('<h4 class="mh">Country by country</h4>')
    for c in countries:
        a.append('<h3 id="%s">%s</h3>' % (D.anchor(c, "ctry"), D.h(c)))
        a.append(scroll(country_section(c, res, src, cov, today)))

    a.append('<h4 class="mh">The sources</h4>')
    a.append(scroll(source_list(src, today)))
    a.append("</section>")
    return "".join(a), anchors, names
