"""The regional capacity mix, added up from the map the note already draws.

Every country pane opens on its own capacity donut; the regional pane had none,
because the note never drew one.  Rather than type a second set of numbers, the
regional donut is summed from the per-country rings on the regional map, which
carry the megawatts of each fuel as data attributes.  Same geometry and same
classes as a country donut, so the two read as one family.
"""
from __future__ import annotations

import math
import re

# a ring slice on the regional map: fuel, megawatts and the colour it is drawn
SLICE = re.compile(r'class="ms"[^>]*fill="(#[0-9A-Fa-f]{6})"[^>]*'
                   r'data-f="([a-z]+)"[^>]*data-mw="([\d.]+)"')
STROKE = re.compile(r'class="ms"[^>]*stroke="(#[0-9A-Fa-f]{6})"[^>]*'
                    r'data-f="([a-z]+)"[^>]*data-mw="([\d.]+)"')

CX = CY = 75.0        # the frame a country donut is drawn in
R_OUT = 69.0
R_IN = 40.0


def totals(svg: str) -> list:
    """[(fuel, colour, MW)] over every country ring, largest first."""
    mw, ink = {}, {}
    for finder in (SLICE, STROKE):
        for colour, fuel, val in finder.findall(svg):
            mw[fuel] = mw.get(fuel, 0.0) + float(val)
            ink.setdefault(fuel, colour)
    return sorted(((f, ink[f], v) for f, v in mw.items()),
                  key=lambda t: -t[2])


def _point(r: float, ang: float) -> tuple:
    return CX + r * math.cos(ang), CY + r * math.sin(ang)


def _slice(a0: float, a1: float, colour: str, fuel: str, val: float,
           pct: int) -> str:
    laf = 1 if (a1 - a0) > math.pi else 0
    x1o, y1o = _point(R_OUT, a0)
    x2o, y2o = _point(R_OUT, a1)
    x2i, y2i = _point(R_IN, a1)
    x1i, y1i = _point(R_IN, a0)
    d = ("M%.1f,%.1f A%.1f,%.1f 0 %d 1 %.1f,%.1f L%.1f,%.1f "
         "A%.1f,%.1f 0 %d 0 %.1f,%.1f Z"
         % (x1o, y1o, R_OUT, R_OUT, laf, x2o, y2o, x2i, y2i,
            R_IN, R_IN, laf, x1i, y1i))
    return ('<path class="ds" d="%s" fill="%s" data-f="%s" data-mw="%d" '
            'data-p="%d"/>' % (d, colour, fuel, round(val), pct))


def donut(svg: str) -> str:
    """The regional capacity donut and its legend, in a country pane's markup."""
    parts = totals(svg)
    if not parts:
        return ""
    total = sum(p[2] for p in parts)
    paths, rows, ang = [], [], -math.pi / 2
    for fuel, colour, val in parts:
        pct = int(round(val / total * 100))
        end = ang + 2 * math.pi * val / total
        paths.append(_slice(ang, end, colour, fuel, val, pct))
        rows.append('<div class="dl"><span class="sw" style="background:%s">'
                    '</span>%s<b>%.1f GW &middot; %d%%</b></div>'
                    % (colour, fuel[:1].upper() + fuel[1:], val / 1000.0, pct))
        ang = end
    return ('<div class="donutwrap">'
            '<svg class="donut" viewBox="0 0 150 150">%s'
            '<text class="dc-v" x="75.0" y="73.0" text-anchor="middle">%.0f'
            '</text><text class="dc-l" x="75.0" y="90.0" text-anchor="middle">'
            'GW</text></svg><div class="dleg">%s</div></div>'
            % ("".join(paths), total / 1000.0, "".join(rows)))
