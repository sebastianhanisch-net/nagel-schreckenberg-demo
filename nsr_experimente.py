"""Rechenvorschriften der Hauptansicht und der sechs Experimente (live; die eingefrorenen Zahlen kommen aus `nsr_tabellen`).

Jede Funktion bekommt nur ihre Eingaben und gibt ein einfaches dict zurück (Zahlen, Felder); die App zeichnet und schreibt die Verdikte (`nsr_evaluation`).
Zeiten: Die Live-Rechnungen sind auf höchstens etwa 10 Sekunden je Klick ausgelegt (Messung im Bericht); Längeres steht vorgerechnet in `data/`."""

import numpy as np

import nsr_constants as C
import nsr_exakt as EX
import nsr_messung as M
import nsr_nasch as NS
import nsr_regel184 as R184
import nsr_tabellen as T
from nsr_zufall import VecSplitMix64, zelle_seed

START_CODE = {"gleichmaessig": 1, "zufall": 2, "block": 3}


# --- Hauptansicht ---------------------------------------------------------------------------------------------------------------------------------

def ring_analyse(L: int, N: int, vmax: int, p: float, start: str, vorab: int, seed: int) -> dict:
    """Ein Lauf für das Raum-Zeit-Bild (T_BILD Schritte nach `vorab` Einschwingschritten) und die Mittelung über C.MITTEL_STARTS unabhängige Starts.

    `feld[t, x]` ist die Geschwindigkeit des Fahrzeugs in Zelle x nach t Schritten (Zeile 0: Zustand vor dem ersten Bildschritt), -1 für eine freie Zelle."""
    rng = VecSplitMix64(zelle_seed(seed, L, N, vmax, round(p * 100), START_CODE[start]))
    pos, v = M.anfangszustand(start, rng, 1, L, N, vmax)
    pos, v = NS.laufe(pos, v, L, vmax, p, rng, vorab)
    feld = np.full((C.T_BILD + 1, L), -1, dtype=np.int64)
    feld[0, pos[0] % L] = v[0]
    summe_v = np.zeros(1)
    steht = 0
    for t in range(1, C.T_BILD + 1):
        pos, v = NS.schritt(pos, v, L, vmax, p, rng)
        feld[t, pos[0] % L] = v[0]
        summe_v += v.sum(axis=1)
        steht += int((v == 0).sum())
    mittel = M.zelle(L, N, p, vmax, C.MITTEL_STARTS, vorab, C.MITTEL_SCHRITTE, zelle_seed(seed, L, N, vmax, round(p * 100), START_CODE[start], 1), start)
    return {
        "feld": feld,
        "J_bild": float(summe_v[0] / C.T_BILD / L),
        "f0_bild": steht / (C.T_BILD * N) if N else 0.0,
        "J": mittel["J"], "J_se": mittel["J_se"], "f0": mittel["f0"], "q": mittel["q"],
    }


# --- Experiment 1: Regel 184 ------------------------------------------------------------------------------------------------------------------------

def e1_start(form: str, L: int, N: int, seed: int):
    if form == "block":
        return R184.start_block(L, N)
    if form == "abwechselnd":
        return R184.start_abwechselnd(L, N)
    return R184.start_zufall(L, N, VecSplitMix64(zelle_seed(seed, L, N, 184)), 1)[0]


def e1_lauf(L: int, N: int, form: str, seed: int) -> dict:
    """Ein Lauf (3 L Schritte) für das Bild und die größte Einschwingzeit: für L <= 14 aus der eingefrorenen Aufzählung aller 2^L Zustände, sonst über C.E1_STARTS Zufallsstarts."""
    T_ = 3 * L
    feld, fahrer = R184.simuliere(e1_start(form, L, N, seed), T_)
    t_ein = R184.einschwingzeit(fahrer, N, L)
    if L <= C.E1_ENUM_MAX:
        groesst = int(T.lade("regel184")[(L,)]["einschwing"][str(N)])
        quelle, starts = "aufzaehlung", 2 ** L
    else:
        z = R184.start_zufall(L, N, VecSplitMix64(zelle_seed(seed, L, N, 1840)), C.E1_STARTS)
        _, f = R184.simuliere(z, T_)
        groesst = int(R184.einschwingzeit(f, N, L).max())
        quelle, starts = "zufall", C.E1_STARTS
    return {"feld": feld, "fahrer": fahrer, "t_ein": t_ein, "m": R184.fluss_formel(N, L), "groesst": groesst,
            "formel": R184.formel_einschwingzeit(N, L), "quelle": quelle, "starts": starts}


# --- Experiment 2: Fundamentaldiagramm ----------------------------------------------------------------------------------------------------------

def e2_dichten(L: int, raster: float):
    """Fahrzeugzahlen des Rasters: rho = 0,04 bis 0,30 (Raster 0,05: ab 0,05)."""
    schritt = int(round(raster * 100))
    return [int(round(r * L / 100)) for r in range(4, 31) if r % schritt == 0]


def e2_live_erlaubt(L: int, raster: float) -> bool:
    """L = 1200 nur auf dem gröberen Raster (die Wanduhrzeit bleibt unter etwa 10 s); L = 400 auf jedem."""
    return L <= 400 or raster >= 0.02


def e2_live(L: int, p: float, vmax: int, raster: float) -> list:
    """Fundamentaldiagramm live: 16 Starts, 3000 Schritte Einschwingen, 1500 Messen; Zeilen wie die eingefrorenen (rho, J, J_se, f0, q)."""
    zeilen = M.fundamentaldiagramm(L, e2_dichten(L, raster), p, vmax, C.E2_LIVE_STARTS, C.E2_LIVE_T0, C.E2_LIVE_T1, C.E2_LIVE_BASIS)
    return sorted(zeilen, key=lambda z: z["rho"])


def e2_eingefroren(p: float, vmax: int, L: int) -> list | None:
    """Zeilen aus der Tabelle (Menge A), falls es sie gibt (v_max = 5 und p auf dem Raster der Tabelle), sonst None."""
    if vmax != T.VMAX or p not in T.FEIN_PS or (L == T.L400_L and p == 0):
        return None
    return T.fein_zeilen("A", p, L)


# --- Experiment 3: Stau aus dem Nichts? ----------------------------------------------------------------------------------------------------------

def e3_lauf(start: str, p: float, N: int) -> dict:
    """L = 600, v_max = 5, 40 Starts: Zeit bis zum ersten Halt (Grenze 5000 Schritte) und, nach 2000 Schritten Einschwingen, f0 und q über 1000 Schritte."""
    L, R, vmax = C.E3_L, C.E3_STARTS, T.VMAX
    s1 = zelle_seed(C.E3_BASIS, round(p * 100), N, START_CODE[start], 1)
    erster = M.erster_halt(L, N, p, vmax, R, C.E3_GRENZE, s1, start)
    rng = VecSplitMix64(zelle_seed(C.E3_BASIS, round(p * 100), N, START_CODE[start], 2))
    pos, v = M.anfangszustand(start, rng, R, L, N, vmax)
    pos, v = NS.laufe(pos, v, L, vmax, p, rng, C.E3_T0)
    m = M.messe(pos, v, L, vmax, p, rng, C.E3_T1)
    angehalten = int((erster > 0).sum())
    return {"angehalten": angehalten, "median_halt": float(np.median(erster[erster > 0])) if angehalten else None,
            "f0": float(m["f0"].mean()), "f0_max_start": float(m["f0"].max()), "q": float(m["q"].mean()), "J": float(m["J"].mean())}


# --- Experiment 4: Ringlänge ------------------------------------------------------------------------------------------------------------------------

def e4_live(L: int, p: float, rho: float) -> dict:
    """Eine Zelle bei Ringlänge L <= 800: 40 Starts, 6000 Schritte Einschwingen, 3000 Messen (Zufalls-Seed-Menge der App, nicht die der eingefrorenen Tabelle)."""
    N = int(round(rho * L))
    return M.zelle(L, N, p, T.VMAX, C.E4_LIVE_STARTS, C.E4_LIVE_T0, C.E4_LIVE_T1, zelle_seed(C.E4_BASIS, round(p * 100), L, N, T.VMAX))


# --- Experiment 5: Einschwingen und Anfangszustand --------------------------------------------------------------------------------------------

def e5_live(L: int, p: float, rho: float) -> dict:
    """8 Fenster zu 1000 Schritten, 20 Starts, beide Anfangszustände; Liste (J, J_se, f0) je Fenster."""
    N = int(round(rho * L))
    return {kind: M.fenster(L, N, p, T.VMAX, C.E5_LIVE_STARTS, C.E5_LIVE_FENSTER, C.E5_BREITE, zelle_seed(C.E5_BASIS, L, round(p * 100), N, START_CODE[kind]), kind)
            for kind in T.START_KINDER}


# --- Experiment 6: exakter Ring ---------------------------------------------------------------------------------------------------------------

def e6_lauf(L: int, N: int, p: float) -> dict:
    ex = EX.exakter_fluss(L, N, p)
    sim = M.zelle(L, N, p, 1, C.E6_SIM_STARTS, C.E6_SIM_T0, C.E6_SIM_T1, zelle_seed(C.E6_BASIS, L, N, round(p * 100)))
    return {"J": ex["J"], "zustaende": ex["zustaende"], "rest": ex["rest"], "formel": EX.formel_unendlich(N / L, p), "J_sim": sim["J"], "J_sim_se": sim["J_se"]}
