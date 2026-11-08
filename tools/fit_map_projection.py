"""Recover the map projection of every baked SVG map in the CASA regional note.

The note maps carry no generator: only path data in an arbitrary pixel frame.
Each map is fitted by projecting the World Bank country polygons through a
candidate conic and minimising the distance from every SVG outline vertex to the
nearest projected vertex, re-solving a 2x3 affine inside each evaluation.  The
result lets any other geographic layer -- WB official boundaries above all -- be
drawn in the same frame as the plants, rivers and network already there.

Maps are addressed by the pane they sit in plus their index, e.g. "sp-REG#1".
Nothing here names a country: the perimeter is read from the data-n attributes
carried by the map itself.

Boundary data: World Bank Official Boundaries, Data Catalog dataset 0038272.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "casa_map_projection.json")

PANE = re.compile(r'id="(sp-[A-Za-z0-9]+)"')
SVG = re.compile(r'<svg class="imap" viewBox="([^"]+)"')
CC = re.compile(r'<path class="cc[^"]*" d="([^"]*)"[^>]*data-n="([A-Za-z]{3})"')
PT = re.compile(r"(-?\d+(?:\.\d+)?)[ ,](-?\d+(?:\.\d+)?)")


def maps_in(note: str):
    """Yield (key, viewBox, svg_html) for every interactive map in the note."""
    panes = [(m.group(1), m.start()) for m in PANE.finditer(note)]
    bounds = [(pid, s, panes[i + 1][1] if i + 1 < len(panes) else len(note))
              for i, (pid, s) in enumerate(panes)]
    for pid, start, end in bounds:
        seg = note[start:end]
        for n, m in enumerate(SVG.finditer(seg)):
            end_svg = seg.find("</svg>", m.start())
            yield "%s#%d" % (pid, n), m.group(1), seg[m.start():end_svg]


def plain_map(note: str, viewbox: str):
    """Locate an SVG that is not one of the interactive maps, by its viewBox."""
    k = note.find('viewBox="%s"' % viewbox)
    if k < 0:
        raise KeyError(viewbox)
    start = note.rfind("<svg", 0, k)
    return viewbox, note[start:note.find("</svg>", k)]


def plain_points(svg: str, fill: str):
    """Every vertex of the paths drawn with one fill: the country layer."""
    pts = []
    for m in re.finditer(r'<path d="([^"]*)"[^>]*fill="%s"' % re.escape(fill), svg):
        pts.extend((float(a), float(b)) for a, b in PT.findall(m.group(1)))
    return np.array(pts)


def outline_points(svg: str):
    """Every vertex of the country outlines, and the ISO codes they cover."""
    pts, iso = [], set()
    for d, code in CC.findall(svg):
        pts.extend((float(a), float(b)) for a, b in PT.findall(d))
        iso.add(code.upper())
    return np.array(pts), iso


def densify(ring: np.ndarray, step: float) -> np.ndarray:
    out = []
    for i in range(len(ring) - 1):
        a, b = ring[i], ring[i + 1]
        n = max(1, int(np.hypot(*(b - a)) / step))
        out.append(a + (b - a) * np.arange(n)[:, None] / n)
    out.append(ring[-1:])
    return np.vstack(out)


def reference(geojson_path: str, iso: set, step: float = 0.01,
              key_field: str = "ISO_A3") -> np.ndarray:
    """Densified lon/lat cloud of the outlines the map is expected to show."""
    with open(geojson_path, encoding="utf-8") as fh:
        fc = json.load(fh)
    rings = []

    def walk(co):
        if isinstance(co[0][0], (int, float)):
            rings.append(np.array(co))
        else:
            for part in co:
                walk(part)

    for feat in fc["features"]:
        if feat["properties"].get(key_field) in iso:
            walk(feat["geometry"]["coordinates"])
    return np.vstack([densify(r, step) for r in rings if len(r) > 3])


class Fitter:
    """Least-squares match of one SVG frame against a densified lon/lat cloud."""

    def __init__(self, svg_pts: np.ndarray, dense: np.ndarray, trim: float = 92.0):
        self.svg = svg_pts
        self.lon = np.radians(dense[:, 0])
        self.lat = np.radians(dense[:, 1])
        self.trim = trim

    def project(self, kind: str, lon0: float, lat1: float, lat2: float):
        l1, l2 = math.radians(lat1), math.radians(lat2)
        if kind == "eqc":                       # equirectangular, lat1 = standard
            return (self.lon - math.radians(lon0)) * math.cos(l1), -self.lat
        if kind == "merc":
            return (self.lon - math.radians(lon0)), -np.log(
                np.tan(np.pi / 4 + np.clip(self.lat, -1.5, 1.5) / 2))
        if kind == "lcc":
            n = (math.sin(l1) if abs(l1 - l2) < 1e-9 else
                 math.log(math.cos(l1) / math.cos(l2))
                 / math.log(math.tan(np.pi / 4 + l2 / 2) / math.tan(np.pi / 4 + l1 / 2)))
            F = math.cos(l1) * math.tan(np.pi / 4 + l1 / 2) ** n / n
            rho = F / np.tan(np.pi / 4 + self.lat / 2) ** n
        else:
            n = (math.sin(l1) + math.sin(l2)) / 2
            C = math.cos(l1) ** 2 + 2 * n * math.sin(l1)
            rho = np.sqrt(np.maximum(C - 2 * n * np.sin(self.lat), 0)) / n
        th = n * (self.lon - math.radians(lon0))
        return rho * np.sin(th), -rho * np.cos(th)

    def score(self, kind: str, params, iters: int = 6):
        x, y = self.project(kind, *params)
        if not (np.isfinite(x).all() and np.isfinite(y).all()) or x.max() == x.min():
            return 1e9, None, None
        k = (self.svg[:, 0].max() - self.svg[:, 0].min()) / (x.max() - x.min())
        M = np.array([[k, 0.0], [0.0, -k]])
        t = np.array([self.svg[:, 0].min() - k * x.min(),
                      self.svg[:, 1].max() + k * y.min()])
        P = np.column_stack([x, y])
        for _ in range(iters):
            d, idx = cKDTree(P @ M.T + t).query(self.svg, k=1)
            keep = d < np.percentile(d, self.trim)
            A = np.column_stack([P[idx][keep], np.ones(keep.sum())])
            sol = np.linalg.lstsq(A, self.svg[keep], rcond=None)[0]
            M, t = sol[:2].T, sol[2]
        d, _ = cKDTree(P @ M.T + t).query(self.svg, k=1)
        return float(np.median(d)), (M, t), d

    def fit(self, kinds=("lcc", "aea", "eqc", "merc"), seed=(64.0, 35.0, 47.0)):
        best = None
        for kind in kinds:
            r = minimize(lambda p, k=kind: self.score(k, list(p), 4)[0], seed,
                         method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-4, maxiter=300))
            med, aff, d = self.score(kind, list(r.x), 12)
            if aff is not None and (best is None or med < best[0]):
                best = (med, kind, list(r.x), aff, d)
        return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--note", required=True)
    ap.add_argument("--countries", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only", default="", help="comma-separated map keys")
    ap.add_argument("--viewbox", default="", help="fit one plain SVG, by viewBox")
    ap.add_argument("--fill", default="", help="fill of its country layer")
    ap.add_argument("--key", default="", help="calibration key for that SVG")
    ap.add_argument("--iso", default="", help="ISO_A3 codes the plain SVG shows")
    args = ap.parse_args()

    with open(args.note, encoding="utf-8") as fh:
        note = fh.read()
    only = {k for k in args.only.split(",") if k}

    cal = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            loaded = json.load(fh)
        cal = loaded.get("maps", {})

    dense_cache = {}
    if args.viewbox:
        viewbox, svg = plain_map(note, args.viewbox)
        pts = plain_points(svg, args.fill)
        iso = {c for c in args.iso.split(",") if c}
        med, kind, prm, (M, t), d = Fitter(pts, reference(args.countries, iso)).fit()
        cal[args.key] = dict(kind=kind, lon0=prm[0], lat1=prm[1], lat2=prm[2],
                             M=M.tolist(), t=t.tolist(),
                             viewBox=[float(v) for v in viewbox.split()],
                             iso=sorted(iso), vertices=len(pts),
                             median_px=med, p90_px=float(np.percentile(d, 90)),
                             p99_px=float(np.percentile(d, 99)))
        print("%-14s %-4s lon0=%8.4f lat1=%7.4f lat2=%7.4f | %5d pts | "
              "med %.3f p90 %.3f p99 %.3f px"
              % (args.key, kind, prm[0], prm[1], prm[2], len(pts),
                 med, np.percentile(d, 90), np.percentile(d, 99)))
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(dict(source="fit_map_projection.py", maps=cal), fh, indent=1)
        print(chr(10) + "%d maps -> %s" % (len(cal), args.out))
        return

    for key, viewbox, svg in maps_in(note):
        if only and key not in only:
            continue
        pts, iso = outline_points(svg)
        if len(pts) < 200:
            continue
        ck = frozenset(iso)
        if ck not in dense_cache:
            dense_cache[ck] = reference(args.countries, iso)
        med, kind, prm, (M, t), d = Fitter(pts, dense_cache[ck]).fit()
        cal[key] = dict(kind=kind, lon0=prm[0], lat1=prm[1], lat2=prm[2],
                        M=M.tolist(), t=t.tolist(),
                        viewBox=[float(v) for v in viewbox.split()],
                        iso=sorted(iso), vertices=len(pts),
                        median_px=med, p90_px=float(np.percentile(d, 90)),
                        p99_px=float(np.percentile(d, 99)))
        print("%-10s %-4s lon0=%8.4f lat1=%7.4f lat2=%7.4f | %5d pts | "
              "med %.3f p90 %.3f p99 %.3f px"
              % (key, kind, prm[0], prm[1], prm[2], len(pts),
                 med, np.percentile(d, 90), np.percentile(d, 99)))

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(dict(source="fit_map_projection.py", maps=cal), fh, indent=1)
    print("\n%d maps -> %s" % (len(cal), args.out))


if __name__ == "__main__":
    main()
