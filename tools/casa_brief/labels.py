"""French labels baked into the note, and the palette the brief redraws with.

Two things in the note cannot be reached by the language spans: text baked into
an SVG (river names, basin names, the whole corridor map) and the fuel colours
of the plant dots and capacity rings.  Both are closed lists, so both live here
as plain tables rather than being spread through the drawing code.
"""
from __future__ import annotations

import re

# -- French text the language spans cannot reach -----------------------------

RIVERS = {
    "Amou-Daria": "Amu Darya",
    "Syr-Daria": "Syr Darya",
    "Hari-Roud": "Hari Rud",
    "Irtych": "Irtysh",
    "Ichim": "Ishim",
    "Oural": "Ural",
    "Piandj": "Panj",
    "Vakhch": "Vakhsh",
    "Zeravchan": "Zeravshan",
}

BASINS = {
    "Vallée de Ferghana": "Fergana valley",
    "Bassin d’Ekibastuz": "Ekibastuz basin",
    "Bassin d'Ekibastuz": "Ekibastuz basin",
    "Cascade du Naryn": "Naryn cascade",
    "Cascade Nurek–Rogun": "Nurek–Rogun cascade",
    "Désert du Karakoum": "Karakum desert",
    "Mer d’Aral (vestige)": "Aral Sea (remnant)",
    "Mer d'Aral (vestige)": "Aral Sea (remnant)",
    "Bas Indus": "Lower Indus",
    "CDC « Energiya » · Tachkent": "CDC Energiya · Tashkent",
}

# the corridor map is French end to end: places, countries and its legend
CORRIDOR = {
    "Bichkek": "Bishkek",
    "Tachkent": "Tashkent",
    "Douchanbé": "Dushanbe",
    "Och": "Osh",
    "Mazar-e-Charif": "Mazar-e-Sharif",
    "Toktogoul": "Toktogul",
    "Nourek": "Nurek",
    "Khoudjand": "Khujand",
    "Poul-e-Khomri": "Pul-e-Khumri",
    "Kaboul": "Kabul",
    "KIRGHIZISTAN": "KYRGYZSTAN",
    "TADJIKISTAN": "TAJIKISTAN",
    "OUZBÉKISTAN": "UZBEKISTAN",
    "TURKMÉNISTAN": "TURKMENISTAN",
    "CHINE": "CHINA",
    "INDE": "INDIA",
    "RUSSIE": "RUSSIA",
    "LÉGENDE": "LEGEND",
    "Ligne HVAC 500 kV": "500 kV HVAC line",
    "Ligne HVDC ±500 kV": "±500 kV HVDC line",
    "Réseau tadjik existant": "Existing Tajik network",
    "Centrale hydroélectrique": "Hydropower plant",
    "Station de conversion": "Converter station",
    "Poste / point de passage": "Substation / crossing point",
    "Fond de carte : Natural Earth · tracé indicatif":
        "Base map: Natural Earth · indicative alignment",
}

# French that survives inside table cells, where there is no span to drop
CELLS = {
    "— synchrone": "— synchronous",
    "anneau CAPS": "CAPS ring",
    "Nord ↔ Sud (interne)": "North ↔ South (internal)",
    "(interne)": "(internal)",
    "Corridor caspien": "Caspian corridor",
    "(projet)": "(planned)",
    ">projet<": ">planned<",
    "Trilatéral": "Trilateral",
}

# document titles in the assessment tab: the note names a few deliverables in
# French inside the table cells, where there is no language span to drop
DOCS = {
    "jeux pays consolidés": "consolidated country datasets",
    "résultats numériques 6 scénarios": "numerical results, 6 scenarios",
    "+ résultats préliminaires 2023-10": "+ preliminary results 2023-10",
    "+ PPT finaux, cartes réseau 2030/35/40":
        "+ final decks, network maps 2030/35/40",
    "scénarios": "scenarios",
    "scénario": "scenario",
}

GLOSSARY = {}
for _table in (RIVERS, BASINS, CORRIDOR, CELLS, DOCS):
    GLOSSARY.update(_table)

# longest first, so "Mer d'Aral (vestige)" is never cut short by "(vestige)"
_ORDER = sorted(GLOSSARY, key=len, reverse=True)
_FIND = re.compile("|".join(re.escape(k) for k in _ORDER))


def translate(html: str) -> str:
    """Replace every French label the note baked in with its English name."""
    return _FIND.sub(lambda m: GLOSSARY[m.group(0)], html)


# -- palette -----------------------------------------------------------------

# The note draws fuels in saturated screen colours.  On paper-coloured maps they
# shout; these are the same hues pulled back to something printable, and they
# are keyed by the note's own hex so nothing has to know what a fuel is called.
FUEL = {
    "#1E9AF5": "#5389AE",   # hydro   -- a small, quiet blue dot
    "#9A7040": "#A98A62",   # gas
    "#44DAEC": "#84B3BB",   # wind
    "#808890": "#767B80",   # coal
    "#FFD700": "#DCB755",   # solar
    "#7A7068": "#8B7E72",   # oil
    "#C8A8F0": "#A896C2",   # nuclear
    "#6A7888": "#7E868E",   # diesel
    "#52C860": "#7FA673",   # biomass
    "#AEB4BC": "#B0ACA5",   # other
}

# The synchronous-zone tints the note fills countries with are pastel but pull
# in five different directions.  These are the same five zones held to one
# muted family, so the tint reads as a background and the plants read as data.
ZONE = {
    "#DCE8F6": "#CFDDE7",   # CAPS ring
    "#F3E6C4": "#E6DCC2",   # Russian UPS
    "#F2DED6": "#E9D6CD",   # Iran-synchronous
    "#EEE8DB": "#E1DED6",   # islanded
    "#E7DCF1": "#DED7E6",   # South Asia
}

PALETTE = {}
PALETTE.update(FUEL)
PALETTE.update(ZONE)

_HEX = re.compile("|".join(re.escape(k) for k in PALETTE), re.I)


def retint(html: str) -> str:
    """Swap the note's colours for the muted ones, wherever they appear."""
    return _HEX.sub(lambda m: PALETTE[m.group(0).upper()], html)


HYDRO = FUEL["#1E9AF5"]

TRIANGLE = re.compile(r'<polygon points="([\d.]+),([\d.]+) ([\d.]+),([\d.]+) '
                      r'([\d.]+),([\d.]+)" fill="#1B5E7E"[^>]*/>')


def round_hydro(svg: str) -> str:
    """Draw the corridor map's hydro plants as a small blue dot.

    The corridor map marks them with a filled triangle, which is loud next to
    everything else on that drawing and reads as a warning sign; the same dot the
    other maps use for hydro says as much and takes less room.  Its legend key is
    a triangle too, so it is redrawn by the same rule.
    """
    def one(m):
        xs = [float(m.group(i)) for i in (1, 3, 5)]
        ys = [float(m.group(i)) for i in (2, 4, 6)]
        return ('<circle cx="%.1f" cy="%.1f" r="3.4" fill="%s" stroke="#fff" '
                'stroke-width="1.2"/>'
                % (sum(xs) / 3, sum(ys) / 3, HYDRO))
    return TRIANGLE.sub(one, svg)
