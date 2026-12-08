"""Eingefrorene Messtabellen: Parameter, Schlüssel, Rechenvorschrift und Leser (JSON unter `data/`).

Alles, was länger als etwa 10 Sekunden rechnet (Fundamentaldiagramm auf feinem Raster bei L = 1200, Ringlängen bis 3200, Einschwingfenster, der exakte Ring mit 16 Zellen),
steht vorgerechnet in `data/nsr_<name>.json`. Erzeugt und geprüft werden sie von `tools/nsr_make_tables.py` (`--check` rechnet eine Stichprobe jeder Tabelle neu und
vergleicht sie mit der Datei). Die Messvorschrift (`rechne`) steht hier, damit App, Tests und Erzeuger dieselbe benutzen. Zufall: SplitMix64, Zufalls-Seed je Zelle aus
(Basis der Zufalls-Seed-Menge, p in Hundertstel, L, N, ...) über `nsr_zufall.zelle_seed`; zwei Zufalls-Seed-Mengen A und B, wo ein Befund zwei braucht.
Zähleinheiten: siehe `nsr_messung.py`."""

import json
from functools import lru_cache
from pathlib import Path

import nsr_exakt as EX
import nsr_messung as M
import nsr_regel184 as R184
from nsr_zufall import zelle_seed

DATA_DIR = Path(__file__).resolve().parent / "data"

VMAX = 5

# --- B3, B6: Fundamentaldiagramm auf dem Raster 0,01 (L = 1200), Zufalls-Seed-Mengen A und B ------------------------------------------------
FEIN_L, FEIN_STARTS, FEIN_T0, FEIN_T1 = 1200, 60, 4000, 2000
FEIN_PS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
FEIN_NS = tuple(sorted({12 * k for k in range(4, 31)} | {200}))          # rho = 0,04 bis 0,30 in Schritten 0,01 und 1/6
FEIN_BASIS = {"A": 7001, "B": 7002}
# --- Lage des Maximums auf dem Raster 0,005 (um die Lage auf dem Raster 0,01), L = 1200, Zufalls-Seed-Menge 7003 -------------------------------
FEIN005_BASIS = 7003
FEIN005_PS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
# --- L = 400 auf dem Raster 0,01 (Maximum gegen L = 1200) --------------------------------------------------------------------------------------
L400_L = 400
L400_NS = tuple(4 * k for k in range(4, 31))                               # rho = 0,04 bis 0,30
L400_BASIS = 7004
# --- B4: Endlichkeitseffekt (Ringlänge) ---------------------------------------------------------------------------------------------------------
LAENGE_LS = (50, 100, 200, 400, 800, 1600, 3200)
LAENGE_ZELLEN = ((0.5, 0.10), (0.4, 0.10), (0.3, 0.15), (0.2, 0.15), (0.1, 0.15))      # (p, rho)
LAENGE_T0, LAENGE_T1 = 6000, 3000
LAENGE_BASIS = {"A": 7011, "B": 7012}
# --- B5: Einschwingen und Anfangszustand (Fenster zu 1000 Schritten) ----------------------------------------------------------------------------
START_ZELLEN = ((1000, 0.1, 0.15), (1000, 0.1, 0.12), (1000, 0.2, 0.10), (1000, 0.3, 0.10), (1000, 0.5, 0.10),
                (100, 0.1, 0.15), (400, 0.1, 0.15), (2000, 0.1, 0.15), (1000, 0.3, 0.15))                # (L, p, rho)
START_STARTS, START_FENSTER, START_BREITE = 40, 12, 1000
START_BASIS = 7021
START_KINDER = ("zufall", "gleichmaessig")
# --- B7: p = 0, Stau-Anteil gegen Anfangszustand und Dichte ---------------------------------------------------------------------------------
P0_L, P0_STARTS, P0_FENSTER, P0_BREITE = 1000, 40, 5, 2000
P0_RHOS = (0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.52, 0.55, 0.6, 0.7, 0.9)
P0_BASIS = {"A": 7031, "B": 7032}
# --- B8: v_max = 1, Simulation gegen die Formel des unendlichen Rings -------------------------------------------------------------------------
VMAX1_LS, VMAX1_PS = (200, 1000), (0.1, 0.3, 0.5)
VMAX1_STARTS, VMAX1_T0, VMAX1_T1 = 40, 3000, 3000
VMAX1_BASIS = 7041
# --- Exakter Ring (v_max = 1, Dichte 1/2, p = 1/2) ------------------------------------------------------------------------------------------------
EXAKT_LS = (8, 10, 12, 14, 16)
EXAKT_P = 0.5
# --- Regel 184: Aufzählung aller Zustände -----------------------------------------------------------------------------------------------------------
REGEL184_LS = tuple(range(4, 15))

KIND_CODE = {"zufall": 1, "gleichmaessig": 2}


def _fein_keys():
    return [(satz, p, N) for satz in FEIN_BASIS for p in FEIN_PS for N in FEIN_NS]


def _fein_rechne(key):
    satz, p, N = key
    z = M.zelle(FEIN_L, N, p, VMAX, FEIN_STARTS, FEIN_T0, FEIN_T1, zelle_seed(FEIN_BASIS[satz], round(p * 100), FEIN_L, N, VMAX))
    return {"N": N, "rho": N / FEIN_L, **{k: z[k] for k in ("J", "J_se", "f0", "q")}}


def fein_005_keys():
    """Dichten auf dem Raster 0,005 um die Lage des Maximums auf dem Raster 0,01 der Tabelle `fein` (Lage aus Zufalls-Seed-Menge A, je p neun Dichten)."""
    lage = lage_maximum_fein()
    keys = []
    for p in FEIN005_PS:
        mitte = int(round(lage[p] * FEIN_L))
        keys += [(p, mitte + 6 * k) for k in range(-4, 5)]          # 6 Fahrzeuge = 0,005 bei L = 1200
    return keys


def _fein005_rechne(key):
    p, N = key
    z = M.zelle(FEIN_L, N, p, VMAX, FEIN_STARTS, FEIN_T0, FEIN_T1, zelle_seed(FEIN005_BASIS, round(p * 100), FEIN_L, N, VMAX))
    return {"N": N, "rho": N / FEIN_L, **{k: z[k] for k in ("J", "J_se", "f0", "q")}}


def _l400_keys():
    return [(p, N) for p in FEIN_PS[1:] for N in L400_NS]


def _l400_rechne(key):
    p, N = key
    z = M.zelle(L400_L, N, p, VMAX, FEIN_STARTS, FEIN_T0, FEIN_T1, zelle_seed(L400_BASIS, round(p * 100), L400_L, N, VMAX))
    return {"N": N, "rho": N / L400_L, **{k: z[k] for k in ("J", "J_se", "f0", "q")}}


def laenge_starts(L):
    return 100 if L <= 800 else (40 if L == 1600 else 24)


def _laenge_keys():
    return [(satz, p, rho, L) for satz in LAENGE_BASIS for (p, rho) in LAENGE_ZELLEN for L in LAENGE_LS]


def _laenge_rechne(key):
    satz, p, rho, L = key
    N = int(round(rho * L))
    z = M.zelle(L, N, p, VMAX, laenge_starts(L), LAENGE_T0, LAENGE_T1, zelle_seed(LAENGE_BASIS[satz], round(p * 100), L, N, VMAX))
    return {"N": N, "rho": N / L, "starts": laenge_starts(L), **{k: z[k] for k in ("J", "J_se", "f0", "q")}}


def _start_keys():
    return [(kind, L, p, rho) for (L, p, rho) in START_ZELLEN for kind in START_KINDER]


def _start_rechne(key):
    kind, L, p, rho = key
    N = int(round(rho * L))
    fen = M.fenster(L, N, p, VMAX, START_STARTS, START_FENSTER, START_BREITE, zelle_seed(START_BASIS, L, round(p * 100), N, KIND_CODE[kind]), kind)
    return {"N": N, "fenster": [list(f) for f in fen]}


def _p0_keys():
    return [(satz, rho, kind) for satz in P0_BASIS for rho in P0_RHOS for kind in START_KINDER]


def _p0_rechne(key):
    satz, rho, kind = key
    N = int(round(rho * P0_L))
    fen = M.fenster(P0_L, N, 0.0, VMAX, P0_STARTS, P0_FENSTER, P0_BREITE, zelle_seed(P0_BASIS[satz], N, KIND_CODE[kind]), kind)
    return {"N": N, "fenster": [list(f) for f in fen]}


def _vmax1_keys():
    return [(L, p, k) for L in VMAX1_LS for p in VMAX1_PS for k in range(1, 10)]


def _vmax1_rechne(key):
    L, p, k = key
    N = int(round(k / 10 * L))
    z = M.zelle(L, N, p, 1, VMAX1_STARTS, VMAX1_T0, VMAX1_T1, zelle_seed(VMAX1_BASIS, L, round(p * 100), N, 1))
    return {"N": N, "rho": N / L, "J": z["J"], "J_se": z["J_se"], "formel": EX.formel_unendlich(N / L, p)}


def _exakt_keys():
    return [(L,) for L in EXAKT_LS]


def _exakt_rechne(key):
    (L,) = key
    e = EX.exakter_fluss(L, L // 2, EXAKT_P)
    return {"N": L // 2, "J": e["J"], "zustaende": e["zustaende"], "rest": e["rest"], "formel": EX.formel_unendlich(0.5, EXAKT_P)}


def _regel184_keys():
    return [(L,) for L in REGEL184_LS]


def _regel184_rechne(key):
    (L,) = key
    a = R184.aufzaehlung_einschwingzeit(L)
    return {"einschwing": {str(n): t for n, t in a["einschwing"].items()}, "ab_2L_exakt": a["ab_2L_exakt"]}


def _kosten(starts, N, schritte):
    return starts * max(N, 1) * schritte


# name -> (Schlüssel, Rechenvorschrift, Kostenschätzung eines Schlüssels (Elemente x Schritte) für die Stichprobe von --check)
TABELLEN = {
    "regel184": (_regel184_keys, _regel184_rechne, lambda k: 2 ** k[0] * 3 * k[0]),
    "fein": (_fein_keys, _fein_rechne, lambda k: _kosten(FEIN_STARTS, k[2], FEIN_T0 + FEIN_T1)),
    "fein005": (fein_005_keys, _fein005_rechne, lambda k: _kosten(FEIN_STARTS, k[1], FEIN_T0 + FEIN_T1)),
    "l400": (_l400_keys, _l400_rechne, lambda k: _kosten(FEIN_STARTS, k[1], FEIN_T0 + FEIN_T1)),
    "laenge": (_laenge_keys, _laenge_rechne, lambda k: _kosten(laenge_starts(k[3]), int(round(k[2] * k[3])), LAENGE_T0 + LAENGE_T1)),
    "start": (_start_keys, _start_rechne, lambda k: _kosten(START_STARTS, int(round(k[3] * k[1])), START_FENSTER * START_BREITE)),
    "p0": (_p0_keys, _p0_rechne, lambda k: _kosten(P0_STARTS, int(round(k[1] * P0_L)), P0_FENSTER * P0_BREITE)),
    "vmax1": (_vmax1_keys, _vmax1_rechne, lambda k: _kosten(VMAX1_STARTS, int(k[2] / 10 * k[0]), VMAX1_T0 + VMAX1_T1)),
    "exakt": (_exakt_keys, _exakt_rechne, lambda k: 2 ** k[0]),
}
# Reihenfolge der Erzeugung (fein005 liest die Lage aus fein)
REIHENFOLGE = ("regel184", "exakt", "laenge", "p0", "vmax1", "l400", "start", "fein", "fein005")


def rechne(name: str, key):
    return TABELLEN[name][1](tuple(key))


def datei(name: str) -> Path:
    return DATA_DIR / f"nsr_{name}.json"


@lru_cache(maxsize=None)
def lade(name: str) -> dict:
    """Tabelle als dict {Schlüssel (Tupel): Datensatz}; der Datensatz enthält die Messwerte (siehe `rechne`)."""
    roh = json.loads(datei(name).read_text(encoding="utf-8"))
    return {tuple(z["key"]): z["wert"] for z in roh["zellen"]}


def lage_maximum_fein(satz: str = "A") -> dict:
    """Dichte (Raster 0,01 bzw. 1/6 bei p = 0) des größten J je p in Zufalls-Seed-Menge `satz` der Tabelle `fein`."""
    t = lade("fein")
    lage = {}
    for p in FEIN_PS:
        zeilen = [(t[(satz, p, N)]["J"], N / FEIN_L) for N in FEIN_NS]
        lage[p] = max(zeilen)[1]
    return lage


def fein_zeilen(satz: str, p: float, L: int = FEIN_L) -> list:
    """Messzeilen (rho, J, J_se, f0, q) der eingefrorenen Fundamentaldiagramme, nach Dichte sortiert. L = 1200 (Menge A oder B) oder 400 (nur p > 0, Menge A)."""
    if L == FEIN_L:
        t = lade("fein")
        zeilen = [t[(satz, p, N)] for N in FEIN_NS]
    elif L == L400_L:
        t = lade("l400")
        zeilen = [t[(p, N)] for N in L400_NS]
    else:
        raise ValueError("eingefroren nur für L = 400 und L = 1200")
    return sorted(zeilen, key=lambda z: z["rho"])


def laenge_zeilen(satz: str, p: float, rho: float) -> list:
    """Messzeilen (L, N, J, J_se, f0, q, starts) der Tabelle `laenge` für eine Zelle (p, rho), nach L sortiert."""
    t = lade("laenge")
    return [{"L": L, **t[(satz, p, rho, L)]} for L in LAENGE_LS]


def start_fenster(kind: str, L: int, p: float, rho: float) -> list:
    """Fenster (J, J_se, f0) der Tabelle `start` (12 Fenster zu 1000 Schritten, 40 Starts)."""
    return [tuple(f) for f in lade("start")[(kind, L, p, rho)]["fenster"]]


def p0_fenster(satz: str, rho: float, kind: str) -> list:
    """Fenster (J, J_se, f0) der Tabelle `p0` (p = 0, L = 1000, 5 Fenster zu 2000 Schritten, 40 Starts)."""
    return [tuple(f) for f in lade("p0")[(satz, rho, kind)]["fenster"]]
