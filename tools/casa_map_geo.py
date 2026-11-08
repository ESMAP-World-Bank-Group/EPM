"""Reproject World Bank official boundaries into the regional note's map space.

The maps embedded in the CASA regional note are baked SVG with no generator left
behind.  Their projection was recovered by fitting the country outlines against
the WB Data Catalog boundaries; the result lives in casa_map_projection.json
(Lambert conformal conic plus a 6-parameter affine, median residual 0.33 px).

Nothing here names a country: the perimeter is passed in by the caller, so the
same module serves any map that shares the calibration.

Boundary data: World Bank Official Boundaries, Data Catalog dataset 0038272,
CC BY 4.0, as prepared by regional-power-explorer/tools/prepare_boundaries.py.
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CALIBRATION = os.path.join(HERE, "casa_map_projection.json")


def load_calibration(key: str, path: str = CALIBRATION) -> dict:
    """One map entry from the fit produced by fit_map_projection.py."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["maps"][key]


def calibration_keys(path: str = CALIBRATION) -> list:
    with open(path, encoding="utf-8") as fh:
        return sorted(json.load(fh)["maps"])


class ConicAffine:
    """Lambert conformal conic (or Albers) followed by a 2x3 affine to pixels."""

    def __init__(self, cal: dict):
        self.kind = cal["kind"]
        self.lon0 = math.radians(cal["lon0"])
        l1, l2 = math.radians(cal["lat1"]), math.radians(cal["lat2"])
        self.k1 = math.cos(l1)
        if self.kind in ("eqc", "merc"):
            pass
        elif self.kind == "lcc":
            self.n = (
                math.sin(l1)
                if abs(l1 - l2) < 1e-9
                else math.log(math.cos(l1) / math.cos(l2))
                / math.log(math.tan(math.pi / 4 + l2 / 2) / math.tan(math.pi / 4 + l1 / 2))
            )
            self.F = math.cos(l1) * math.tan(math.pi / 4 + l1 / 2) ** self.n / self.n
        else:
            self.n = (math.sin(l1) + math.sin(l2)) / 2
            self.C = math.cos(l1) ** 2 + 2 * self.n * math.sin(l1)
        self.M = cal["M"]
        self.t = cal["t"]
        self.view = cal.get("viewBox", [0, 0, 1600, 1898])

    def __call__(self, lon: float, lat: float) -> tuple[float, float]:
        la = math.radians(max(min(lat, 89.9), -89.9))
        if self.kind == "eqc":
            x, y = (math.radians(lon) - self.lon0) * self.k1, -la
            (a, b), (c, d) = self.M
            return a * x + b * y + self.t[0], c * x + d * y + self.t[1]
        if self.kind == "merc":
            x = math.radians(lon) - self.lon0
            y = -math.log(math.tan(math.pi / 4 + la / 2))
            (a, b), (c, d) = self.M
            return a * x + b * y + self.t[0], c * x + d * y + self.t[1]
        if self.kind == "lcc":
            rho = self.F / math.tan(math.pi / 4 + la / 2) ** self.n
        else:
            rho = math.sqrt(max(self.C - 2 * self.n * math.sin(la), 0.0)) / self.n
        th = self.n * (math.radians(lon) - self.lon0)
        x, y = rho * math.sin(th), -rho * math.cos(th)
        (a, b), (c, d) = self.M
        return a * x + b * y + self.t[0], c * x + d * y + self.t[1]


def _rings(geom):
    """Yield every coordinate ring of a (Multi)Polygon or (Multi)LineString."""
    t, co = geom["type"], geom["coordinates"]
    if t == "Polygon":
        yield from co
    elif t == "MultiPolygon":
        for poly in co:
            yield from poly
    elif t == "LineString":
        yield co
    elif t == "MultiLineString":
        yield from co


def _fmt(pts, close: bool, prec: int = 1) -> str:
    f = "%%.%df %%.%df" % (prec, prec)
    out = ["M" + f % pts[0]]
    out += ["L" + f % p for p in pts[1:]]
    if close:
        out.append("Z")
    return "".join(out)


def _drop_collinear(pts, tol: float = 0.25):
    """Thin the polyline: keep a vertex only if it moves the pen more than tol."""
    keep = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - keep[-1][0]) > tol or abs(p[1] - keep[-1][1]) > tol:
            keep.append(p)
    return keep if len(keep) > 1 else pts[:2]


def _clip_polygon(pts, box):
    """Sutherland-Hodgman clip of a ring against the frame rectangle.

    Filled outlines must stay closed, so the ring is cut rather than split: the
    part inside the frame is kept and the cut runs along the frame edge, which
    the renderer hides anyway.
    """
    x0, y0, x1, y1 = box
    edges = ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1))
    out = list(pts)
    for axis, limit, sign in edges:
        if not out:
            return []
        inp, out = out, []
        prev = inp[-1]
        prev_in = (prev[axis] - limit) * sign >= 0
        for cur in inp:
            cur_in = (cur[axis] - limit) * sign >= 0
            if cur_in != prev_in:
                dv = cur[axis] - prev[axis]
                f = 0.0 if dv == 0 else (limit - prev[axis]) / dv
                cut = (prev[0] + (cur[0] - prev[0]) * f,
                       prev[1] + (cur[1] - prev[1]) * f)
                out.append(cut)
            if cur_in:
                out.append(cur)
            prev, prev_in = cur, cur_in
    return out


def _clip_box(pts, box, close: bool):
    """Split a projected ring into the pieces that fall inside box, with margin."""
    x0, y0, x1, y1 = box
    inside = lambda p: x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    if all(inside(p) for p in pts):
        return [(pts, close)]
    if not any(inside(p) for p in pts):
        return []
    parts, cur = [], []
    for p in pts:
        if inside(p):
            cur.append(p)
        elif cur:
            cur.append(p)          # keep one step out so the stroke leaves the frame
            parts.append(cur)
            cur = []
    if cur:
        parts.append(cur)
    return [(p, False) for p in parts if len(p) > 1]


def country_paths(geojson_path: str, proj: ConicAffine, keys=None, key_field="WB_A3",
                  margin: float = 40.0, tol: float = 0.25, exclude=None,
                  prec: int = 1):
    """Return [(props, path_d)] for every country whose outline touches the frame.

    keys=None takes every country; otherwise only those whose key_field is listed,
    minus anything in exclude.  Rings are kept whole -- a filled polygon cut by
    the frame would be closed across the gap -- and simply dropped when their
    bounding box misses the view; the renderer clips the rest.
    """
    with open(geojson_path, encoding="utf-8") as fh:
        fc = json.load(fh)
    vx, vy, vw, vh = proj.view
    box = (vx - margin, vy - margin, vx + vw + margin, vy + vh + margin)
    out = []
    for feat in fc["features"]:
        props = feat["properties"]
        code = props.get(key_field)
        if keys is not None and code not in keys:
            continue
        if exclude and code in exclude:
            continue
        d = []
        for ring in _rings(feat["geometry"]):
            pts = [proj(lon, lat) for lon, lat in ring]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if max(xs) < box[0] or min(xs) > box[2] or max(ys) < box[1] or min(ys) > box[3]:
                continue
            cut = _clip_polygon(pts, box)
            if len(cut) < 3:
                continue
            piece = _drop_collinear(cut, tol)
            if len(piece) > 2:
                d.append(_fmt(piece, True, prec))
        if d:
            out.append((props, "".join(d)))
    return out


DASH = {"Dotted": "2 3", "Tightly Dashed": "4 3", "Dashed": "8 5", "": "4 3"}


def boundary_paths(geojson_path: str, proj: ConicAffine, margin: float = 40.0):
    """Return [(name, style, dasharray, path_d)] for the WB special boundary lines."""
    with open(geojson_path, encoding="utf-8") as fh:
        fc = json.load(fh)
    vx, vy, vw, vh = proj.view
    box = (vx - margin, vy - margin, vx + vw + margin, vy + vh + margin)
    out = []
    for feat in fc["features"]:
        props = feat["properties"]
        style = props.get("STYLE", "")
        d = []
        for line in _rings(feat["geometry"]):
            pts = [proj(lon, lat) for lon, lat in line]
            for piece, _ in _clip_box(pts, box, False):
                piece = _drop_collinear(piece)
                if len(piece) > 1:
                    d.append(_fmt(piece, False))
        if d:
            out.append((props.get("NAME", ""), style, DASH.get(style, "4 3"), "".join(d)))
    return out


def boundary_layer(geojson_path: str, proj: ConicAffine, margin: float = 40.0):
    """Same as boundary_paths but merged into one path per dash style.

    The source splits a disputed boundary into many short segments; drawing them
    as a single path per style keeps the SVG small and the dash phase uniform.
    """
    merged: dict[str, list[str]] = {}
    for _name, style, _dash, d in boundary_paths(geojson_path, proj, margin):
        merged.setdefault(style, []).append(d)
    return [(style, DASH.get(style, "4 3"), "".join(parts))
            for style, parts in merged.items()]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--countries", required=True)
    ap.add_argument("--boundaries", required=True)
    ap.add_argument("--region", default="", help="comma-separated WB_A3 codes")
    ap.add_argument("--map", default="sp-REG#0", help="calibration key")
    args = ap.parse_args()

    proj = ConicAffine(load_calibration(args.map))
    region = {c for c in args.region.split(",") if c}
    cs = country_paths(args.countries, proj)
    bs = boundary_paths(args.boundaries, proj)
    print("countries in frame: %d (region hits %d)"
          % (len(cs), sum(1 for p, _ in cs if p.get("WB_A3") in region)))
    print("special boundaries in frame: %d segments" % len(bs))
    for style, dash, d in boundary_layer(args.boundaries, proj):
        print("  %-16s dash %-6s %6d chars" % (style or "(none)", dash, len(d)))
