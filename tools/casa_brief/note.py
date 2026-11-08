"""Read the CASA regional note and hand back its blocks, in English only.

The note is a single bilingual HTML file: every translated string is a pair of
<span class="l-fr">/<span class="l-en"> siblings, and each sub-pane is a flat
run of <h4 class="mh"> sections.  Nothing here hard-codes a country or a section
title: panes are addressed by their id and sections by the heading text the
caller asks for.
"""
from __future__ import annotations

import html as _html
import re

PANE_RE = 'id="%s"'
SEC_SPLIT = re.compile(r'<h4 class="mh">')
EN_SPAN = re.compile(r'<span class="l-en">(.*?)</span>', re.S)
FR_SPAN = re.compile(r'<span class="l-fr">.*?</span>', re.S)
BOLD = re.compile(r'</?(?:b|strong)>')
TAGS = re.compile(r'<[^>]+>')


def read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def stylesheet(note: str, index: int = 0) -> str:
    """Return the content of the note's Nth <style> block, ids excluded."""
    blocks = [m for m in re.finditer(r"<style>(.*?)</style>", note, re.S)]
    return blocks[index].group(1)


def pane(note: str, pid: str) -> str:
    """Slice one sub-pane out of the note: its own div, opening tag included."""
    i = note.find(PANE_RE % pid)
    if i < 0:
        raise KeyError(pid)
    start = note.rfind("<div", 0, i)
    depth, pos = 0, start
    while True:
        nxt_open = note.find("<div", pos + 1)
        nxt_close = note.find("</div>", pos + 1)
        if nxt_close < 0:
            return note[start:]
        if 0 <= nxt_open < nxt_close:
            depth += 1
            pos = nxt_open
        else:
            if depth == 0:
                return note[start:nxt_close]
            depth -= 1
            pos = nxt_close


def sections(pane_html: str) -> list[tuple[str, str]]:
    """Split a pane into [(english title, body html)], preamble titled ''."""
    parts = SEC_SPLIT.split(pane_html)
    out = [("", parts[0])]
    for body in parts[1:]:
        m = EN_SPAN.search(body)
        title = text(m.group(1)) if m else ""
        # the heading itself is the first two language spans; drop them
        cut = body.find("</h4>")
        out.append((title, body[cut + 5:] if cut > 0 else body))
    return out


def section(pane_html: str, title: str) -> str:
    """Body of the section whose English heading equals title (case-folded)."""
    want = title.strip().lower()
    for name, body in sections(pane_html):
        if name.strip().lower() == want:
            return body
    raise KeyError(title)


SPAN_OPEN = re.compile(r'<span class="l-(fr|en)"[^>]*>')
SPAN_ANY = re.compile(r"<span\b|</span>")


def _span_end(html: str, start: int) -> int:
    """Index just past the </span> that closes the span opening at start."""
    depth, pos = 0, start
    while True:
        m = SPAN_ANY.search(html, pos)
        if not m:
            return len(html)
        if m.group(0) == "</span>":
            if depth == 0:
                return m.end()
            depth -= 1
        else:
            depth += 1
        pos = m.end()


def english(html: str) -> str:
    """Drop the French half of every translated pair and unwrap the English.

    Translated spans nest -- a French sentence can carry a <span class="yr">
    inside it -- so the closing tag has to be matched by depth, not by the first
    </span> that comes along, or half the French sentence stays on the page.
    """
    out, pos = [], 0
    while True:
        m = SPAN_OPEN.search(html, pos)
        if not m:
            out.append(html[pos:])
            return "".join(out)
        end = _span_end(html, m.end())
        out.append(html[pos:m.start()])
        if m.group(1) == "en":
            out.append(english(html[m.end():end - len("</span>")]))
        pos = end


def unbold(html: str) -> str:
    """Remove emphasis tags, keeping their text: the brief carries no bold."""
    return BOLD.sub("", html)


def text(html: str) -> str:
    return re.sub(r"\s+", " ", TAGS.sub("", html)).strip()


def clean(html: str) -> str:
    """The usual pipeline for transplanted prose."""
    return unbold(english(html))
