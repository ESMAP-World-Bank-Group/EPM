"""Rework the regional-note maps: World Bank boundaries, quieter rivers.

The note maps are baked SVG whose projection was recovered by
fit_map_projection.py, so any geographic layer can be redrawn in their frame.
Here the two country layers are regenerated from the WB official boundaries and
a dashed layer is added for the boundaries the Bank shows as special.

Every other layer of the map -- network, plants, rivers, labels -- is left
exactly as the note had it, so the swap costs nothing but the outlines.
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casa_map_geo import (ConicAffine, _rings, boundary_layer,  # noqa: E402
                          country_paths, load_calibration)

DISCLAIMER = ("Country boundaries, colours, denominations and other information "
              "shown on this map do not imply any judgment on the legal status of "
              "any territory, or any endorsement or acceptance of such boundaries.")


def find_group(svg: str, cls: str) -> tuple[int, int, int]:
    """Return (open_start, content_start, content_end) of <g class="cls">."""
    open_tag = '<g class="%s">' % cls
    i = svg.find(open_tag)
    if i < 0:
        raise KeyError(cls)
    start = i + len(open_tag)
    depth, pos = 1, start
    while depth:
        nxt_open = svg.find("<g", pos)
        nxt_close = svg.find("</g>", pos)
        if nxt_close < 0:
            raise ValueError("unbalanced group " + cls)
        if 0 <= nxt_open < nxt_close:
            depth += 1
            pos = nxt_open + 2
        else:
            depth -= 1
            pos = nxt_close + 4
    return i, start, pos - 4


def region_style(svg: str) -> dict:
    """The class/fill/stroke each in-region country is drawn with today."""
    out = {}
    for m in re.finditer(r'<path class="(cc[^"]*)" d="[^"]*"([^>]*)data-n="([A-Za-z]{3})"',
                         svg):
        attrs = m.group(2)
        out[m.group(3).upper()] = dict(
            cls=m.group(1),
            fill=(re.search(r'fill="([^"]*)"', attrs) or [None, "#ffffff"])[1],
            stroke=(re.search(r'stroke="([^"]*)"', attrs) or [None, "#6f6a61"])[1],
            width=(re.search(r'stroke-width="([^"]*)"', attrs) or [None, "1"])[1],
        )
    return out


def _fmt(x: float) -> str:
    """A stroke width without a trailing zero: 1.5 stays 1.5, 1.0 becomes 1."""
    return ("%.2f" % x).rstrip("0").rstrip(".")


def swap_boundaries(svg: str, key: str, countries_gj: str, boundaries_gj: str,
                    calibration: str | None = None) -> str:
    """Redraw the country layers of one map from the WB official boundaries."""
    cal = (load_calibration(key, calibration) if calibration
           else load_calibration(key))
    proj = ConicAffine(cal)
    style = region_style(svg)
    region = set(style)

    bg_fill, bg_stroke, bg_width = "#f1f1f4", "#d3d3d9", "0.6"
    bo = re.search(r'<g class="bg">\s*<path[^>]*fill="([^"]*)"[^>]*'
                   r'stroke="([^"]*)"[^>]*stroke-width="([^"]*)"', svg)
    if bo:
        bg_fill, bg_stroke, bg_width = bo.groups()

    # neighbours are grey filler: a coarser outline saves a third of the payload
    bg = ['<path d="%s" fill="%s" stroke="%s" stroke-width="%s"/>'
          % (d, bg_fill, bg_stroke, bg_width)
          for _props, d in country_paths(countries_gj, proj, exclude=region, tol=1.0, prec=0)]
    reg = []
    for props, d in country_paths(countries_gj, proj, keys=region, tol=0.25):
        st = style[props["WB_A3"]]
        reg.append('<path class="%s" d="%s" fill="%s" stroke="%s" '
                   'stroke-width="%s" data-n="%s"/>'
                   % (st["cls"], d, st["fill"], st["stroke"], st["width"],
                      props["WB_A3"]))

    # A special boundary takes the world border style, never the region one.
    # That is what the explorer does (src/utils/basemap.js: the broken layers
    # paint with the same worldBdr colour and width as the solid world border),
    # and it is the whole point of the convention: a line the Bank draws broken
    # must not read as heavier than the lines it sits between. Drawn in the
    # region outline it came out the darkest thing on the map, because most of
    # these boundaries fall outside the region, among neighbours drawn pale.
    # A dot is only as across as the line is wide, so the dotted style needs a
    # wider stroke to survive rasterising -- the same 2.5 the explorer uses.
    broken = [b for b in boundary_layer(boundaries_gj, proj) if b[0]]

    # A broken border runs along an edge a country polygon has already drawn
    # solid: Pakistan's own outline follows the line of control, and a dashed
    # line laid straight on top of it only reads as a solid line wearing dashes.
    # Mask that edge back out first, in the fill the boundary lies in, exactly
    # as the explorer's boundaries-mask layer does. Every broken border here is
    # a land boundary between two fills a shade apart, so the mask never shows.
    mwidth = max([float(st["width"]) for st in style.values()] or [1.0]) * 2.2
    mask = "".join(
        '<path class="wbb-m" d="%s" fill="none" stroke="%s" stroke-width="%s" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        % (d, bg_fill, _fmt(mwidth))
        for _style_name, _dash, d in broken)

    lines = mask + "".join(
        '<path d="%s" fill="none" stroke="%s" stroke-width="%s" '
        'stroke-dasharray="%s" stroke-linecap="%s" data-style="%s"/>'
        % (d, bg_stroke,
           _fmt(float(bg_width) * (2.5 if style_name == "Dotted" else 1.0)),
           dash, "round" if style_name == "Dotted" else "butt", style_name)
        for style_name, dash, d in broken)

    # replace the two country layers, then hang the special boundaries off reg
    i0, c0, c1 = find_group(svg, "bg")
    svg = svg[:c0] + "".join(bg) + svg[c1:]
    i0, c0, c1 = find_group(svg, "reg")
    svg = svg[:c0] + "".join(reg) + svg[c1:]
    end = svg.find("</g>", c0 + len("".join(reg)))
    return svg[:end + 4] + '<g class="wbb">' + lines + "</g>" + svg[end + 4:]


FR_TEXT = re.compile(r'<text class="l-fr"[^>]*>.*?</text>', re.S)


def polish(svg: str) -> str:
    """Settle the label layers of a map: one language, one class to style.

    Country names are baked as a French/English pair of <text> elements, which
    the language spans never reach because they are not spans: the French one is
    cut here and the English one gets a class of its own, so the stylesheet can
    make it the quiet background name the donuts sit on.
    """
    svg = FR_TEXT.sub("", svg)
    svg = svg.replace('<text class="l-en"', '<text class="nlab"')
    # the regional maps are drawn in a 1600-unit frame and the country maps in a
    # 900-unit one, so a font size in user units means two different things: the
    # wider frame is marked here and the stylesheet scales its text back up
    m = re.search(r'viewBox="0 0 (\d+)', svg)
    if m and int(m.group(1)) > 1200:
        svg = svg.replace('<svg class="imap"', '<svg class="imap wide"', 1)
    return svg


NLAB = re.compile(r'<text class="nlab" x="([\d.]+)" y="([\d.]+)"')
RING = re.compile(r'<g class="mixc"[^>]*>.*?<circle cx=([\d.]+) cy=([\d.]+) '
                  r'r="([\d.]+)" fill="none"', re.S)


def settle_names(svg: str, gap: float = 30.0) -> str:
    """Slide a background country name clear of the ring drawn on top of it.

    The names are placed for a map that had nothing over them; on the capacity
    map a ring can land on the same spot, so any name caught under one drops
    below it rather than being read through a donut hole.
    """
    rings = [(float(a), float(b), float(r)) for a, b, r in RING.findall(svg)]
    if not rings:
        return svg

    def one(m):
        x, y = float(m.group(1)), float(m.group(2))
        for cx, cy, r in rings:
            if ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 < r + gap * 0.5:
                return '<text class="nlab" x="%.1f" y="%.1f"' % (x, cy + r + gap)
        return m.group(0)
    return NLAB.sub(one, svg)


def order_by_key(note_maps) -> list:
    """Helper for callers that want the maps of one pane in document order."""
    return sorted(note_maps, key=lambda k: (k.split("#")[0], int(k.split("#")[1])))


# -- capacity donuts ---------------------------------------------------------

WEDGE = re.compile(r'<path class="ms" d="M([\d.]+),([\d.]+) L([\d.]+),([\d.]+) '
                   r'A([\d.]+),[\d.]+ 0 ([01]) 1 ([\d.]+),([\d.]+) Z"([^>]*)/>')
DISC = re.compile(r'<circle class="ms" cx=([\d.]+) cy=([\d.]+) r="([\d.]+)"'
                  r' fill="([^"]*)"([^>]*)/>')
HOLE = 0.64          # inner radius, as a share of the outer one

# How much room a ring's hole gives its total.  The map writes every total at
# one size (see donuts); this is what decides which size that is, and which
# rings are too small to take it.  The unit is not repeated seven times: the
# line under the map names it once.
DIGIT_EM = 0.63      # advance of a digit in the face the brief sets these in
DOT_EM = 0.32
HOLE_FILL = 0.99     # share of the hole's width a number may take
NUM_CAP = 0.85       # ... and never taller than this share of the ring radius


def _num_size(value: str, r: float) -> float:
    """The largest the centre total can be drawn and still sit in the hole."""
    ems = sum(DIGIT_EM if c.isdigit() else DOT_EM for c in value) or 1.0
    return min(2 * r * HOLE * HOLE_FILL / ems, r * NUM_CAP)


def _wedge_to_ring(m) -> str:
    """Turn a pie slice into the same slice of a ring, hole cut in the middle."""
    cx, cy, x1, y1, r, laf, x2, y2 = (float(v) for v in m.groups()[:8])
    ri = r * HOLE
    i1 = (cx + (x1 - cx) * HOLE, cy + (y1 - cy) * HOLE)
    i2 = (cx + (x2 - cx) * HOLE, cy + (y2 - cy) * HOLE)
    d = ("M%.1f,%.1f A%.1f,%.1f 0 %d 1 %.1f,%.1f L%.1f,%.1f "
         "A%.1f,%.1f 0 %d 0 %.1f,%.1f Z"
         % (x1, y1, r, r, laf, x2, y2, i2[0], i2[1], ri, ri, laf, i1[0], i1[1]))
    return '<path class="ms" d="%s"%s/>' % (d, m.group(9))


def _disc_to_ring(m) -> str:
    """A single-fuel country has no slices: draw its ring as a thick stroke."""
    cx, cy, r = (float(v) for v in m.groups()[:3])
    mid, width = r * (1 + HOLE) / 2, r * (1 - HOLE)
    return ('<circle class="ms" cx="%.1f" cy="%.1f" r="%.1f" fill="none" '
            'stroke="%s" stroke-width="%.1f"%s/>'
            % (cx, cy, mid, m.group(4), width, m.group(5)))


MIXC = re.compile(r'<g class="mixc"[^>]*>.*?</g>', re.S)


def _ring_geometry(g: str) -> tuple:
    """(total as written, centre, radius) of one capacity ring."""
    gw = re.search(r'data-gw="([\d.]+)"', g).group(1)
    outer = re.search(r'<circle cx=([\d.]+) cy=([\d.]+) r="([\d.]+)" '
                      r'fill="none"', g)
    cx, cy, r = (float(v) for v in outer.groups())
    return gw, cx, cy, r


def donuts(svg: str) -> str:
    """Rework the capacity pies into donuts carrying the total in the centre.

    Every total is written at one size, in the middle of its own ring.  Drawing
    each to the room its own hole gave it meant seven numbers in seven sizes,
    which read as a ranking the rings already carry; the map settles instead on
    the one size that fits inside every hole, which is the smallest ring's.
    """
    rings = [_ring_geometry(m.group(0)) for m in MIXC.finditer(svg)]
    if not rings:
        return svg
    size = min(_num_size(gw, r) for gw, _cx, _cy, r in rings)

    def one(m):
        g = m.group(0)
        gw, cx, cy, r = _ring_geometry(g)
        g = WEDGE.sub(_wedge_to_ring, g)
        g = DISC.sub(_disc_to_ring, g)
        hole = ('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="#ffffff" '
                'fill-opacity="0.9" stroke="none"/>' % (cx, cy, r * HOLE))
        centre = ('<text class="donut-v" x="%.1f" y="%.1f" font-size="%.1f" '
                  'text-anchor="middle">%s</text>'
                  % (cx, cy + size * 0.36, size, gw))
        # the country name is already drawn in the background layer and the
        # total is now in the middle, so the label above the ring says nothing
        g = re.sub(r'<text class="pielab"[^>]*>[^<]*</text>', "", g)
        # the hole and its text go last, above every slice
        return g[:-len("</g>")] + hole + centre + "</g>"
    return MIXC.sub(one, svg)



# -- synchronous zones and border arrows -------------------------------------

def _fills(svg: str) -> dict:
    """The fill each country outline carries, by ISO code."""
    return {m.group(2).upper(): m.group(1) for m in re.finditer(
        r'<path class="cc[^"]*"[^>]*fill="([^"]*)"[^>]*data-n="([A-Za-z]{3})"', svg)}


def _project_rings(countries_gj: str, proj, keys) -> dict:
    """Country outlines in the pixel frame of one map, ready for hit testing."""
    with open(countries_gj, encoding="utf-8") as fh:
        fc = json.load(fh)
    out = {}
    for feat in fc["features"]:
        code = feat["properties"].get("WB_A3")
        if code not in keys:
            continue
        out.setdefault(code, []).extend(
            [[proj(lon, lat) for lon, lat in ring]
             for ring in _rings(feat["geometry"])])
    return out


def _inside(pt, rings) -> bool:
    """Even-odd point-in-polygon over every ring of one country."""
    x, y, hit = pt[0], pt[1], False
    for ring in rings:
        for i in range(len(ring) - 1):
            (x1, y1), (x2, y2) = ring[i], ring[i + 1]
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) / (y2 - y1) * (x2 - x1):
                hit = not hit
    return hit


def _locate(pt, polys):
    for code, rings in polys.items():
        if _inside(pt, rings):
            return code
    return None


def _bezier(p0, p1, p2, t):
    u = 1 - t
    return (u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
            u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1])


CURVE = re.compile(r'<path d="M([\d.]+),([\d.]+) Q([\d.]+),([\d.]+) '
                   r'([\d.]+),([\d.]+)"[^>]*stroke="(#[0-9A-Fa-f]{6})"'
                   r'[^>]*stroke-width="([\d.]+)"[^>]*/>')


ARROW_INK = "#2F6E9E"     # one blue for every link: the colour said nothing
ARROW_HALF = 32.0         # half-length of the stroke drawn across the border
ARROW_WIDTH = 3.2

EXISTING_INK = "#2E7D5B"  # the colour the note drew a live link in


def link_ink(html: str) -> str:
    """Redraw whatever stands for a live link in the blue the arrows carry.

    That is the faint curve each arrow is laid over, its label box, and its key
    in the legend.  Only that one hue moves: the two project colours still tie a
    key to the labelled box it names on the map.
    """
    return re.sub(re.escape(EXISTING_INK), ARROW_INK, html, flags=re.I)


def _arrow(curve, polys, half: float = ARROW_HALF):
    """A double-headed arrow where one link crosses the border it serves.

    It is drawn twice: a wide paper-coloured casing first, so the arrow reads
    against whatever tint and outline sit under it, then the arrow itself.
    """
    p0 = (float(curve.group(1)), float(curve.group(2)))
    p1 = (float(curve.group(3)), float(curve.group(4)))
    p2 = (float(curve.group(5)), float(curve.group(6)))

    steps = 200
    prev = _locate(p0, polys)
    for i in range(1, steps + 1):
        t = i / steps
        pt = _bezier(p0, p1, p2, t)
        here = _locate(pt, polys)
        if here is not None and prev is not None and here != prev:
            back = _bezier(p0, p1, p2, max(0.0, t - 2.0 / steps))
            dx, dy = pt[0] - back[0], pt[1] - back[1]
            n = (dx * dx + dy * dy) ** 0.5 or 1.0
            dx, dy = dx / n, dy / n
            a = (pt[0] - dx * half, pt[1] - dy * half)
            b = (pt[0] + dx * half, pt[1] + dy * half)
            d = "M%.1f,%.1f L%.1f,%.1f" % (a[0], a[1], b[0], b[1])
            return ('<path class="xa-c" d="%s" fill="none" stroke="#fbf9f3" '
                    'stroke-width="%.1f" stroke-linecap="round" '
                    'stroke-opacity="0.85"/>'
                    '<path class="xa" d="%s" fill="none" stroke="%s" '
                    'stroke-width="%.1f" stroke-linecap="round" '
                    'marker-start="url(#ah)" marker-end="url(#ah)" '
                    'data-a="%s" data-b="%s"/>'
                    % (d, ARROW_WIDTH + 4.0, d, ARROW_INK, ARROW_WIDTH,
                       prev, here))
        if here is not None:
            prev = here
    return None


def _markers(_colours=()) -> str:
    """One arrow head, small and closed, shared by every link."""
    return ('<defs><marker id="ah" viewBox="0 0 10 7" refX="9.4" refY="3.5" '
            'markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse" '
            'markerUnits="strokeWidth"><path d="M0,0 L10,3.5 L0,7 Z" '
            'fill="%s"/></marker></defs>' % ARROW_INK)


def fold_synchronous(simple: str, zones: str, countries_gj: str,
                     key: str = "sp-REG#1", calibration: str | None = None) -> str:
    """Tint the simplified map by synchronous zone and carry over the links.

    The note kept synchronous zones and interconnections on a third map.  They
    belong with the capacity picture, so the tints become the country fills and
    every link is redrawn as a double-headed arrow at the border it crosses,
    Only the arrow is drawn: the corridor it was cut from used to be left
    underneath as a faint line, which read as a stray tail running off the head.
    """
    tint = _fills(zones)
    simple = re.sub(
        r'(<path class="cc[^"]*"[^>]*)fill="[^"]*"([^>]*data-n="([A-Za-z]{3})")',
        lambda m: m.group(1) + 'fill="%s"' % tint.get(m.group(3).upper(), "#ffffff")
        + m.group(2), simple)

    cal = (load_calibration(key, calibration) if calibration
           else load_calibration(key))
    polys = _project_rings(countries_gj, ConicAffine(cal), set(tint))

    _i, c0, c1 = find_group(zones, "xl")
    xl = zones[c0:c1]

    arrows, colours = [], set()
    for m in CURVE.finditer(xl):
        a = _arrow(m, polys)
        if a:
            arrows.append(a)
            colours.add(m.group(7))

    ilb = "".join(m.group(0) for m in
                  re.finditer(r'<g class="ilb"[^>]*>.*?</g>', zones, re.S))
    layer = (_markers(colours)
             + '<g class="xa-l">' + "".join(arrows) + "</g>"
             + '<g class="ilb-l">' + ilb + "</g>")

    k = simple.find('<g class="mixc"')
    return simple[:k] + layer + simple[k:]
