"""Messungen am Ring-Modell: Fluss, Stau-Anteil, Staulänge, Fenster, Zeit bis zum ersten Halt, Fundamentaldiagramm (eigene Kopie dieser Demo).

Zähleinheiten (überall gleich): Fluss J = Summe der Geschwindigkeiten je Zelle und Schritt (Fahrzeuge je Zelle und Schritt), gemittelt über die Schritte und die
unabhängigen Starts; Stau-Anteil f0 = Anteil der Fahrzeuge mit v = 0 (Zeitmittel); Staulänge q = längste Folge aufeinanderfolgender Fahrzeuge (Reihenfolge auf dem
Ring), die alle stehen (v = 0), an jedem 10. Schritt bestimmt und gemittelt (also ein Mittel der jeweils längsten Folge, nicht der längste je beobachtete). Unsicherheit: Standardfehler
über die Starts (ein Start = ein unabhängiger Lauf)."""

import numpy as np

import nsr_nasch as NS
from nsr_zufall import VecSplitMix64, zelle_seed

SCHNAPPSCHUSS = 10


def standardfehler(a) -> float:
    """Standardfehler des Mittels über die Starts (ddof = 1); NaN bei weniger als zwei Starts."""
    a = np.asarray(a, dtype=float)
    return float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")


def laengste_folge(stehend):
    """Längste zyklische Folge von True entlang der letzten Achse (höchstens die Zahl der Fahrzeuge); `stehend` Form (Starts, N)."""
    R, N = stehend.shape
    if N == 0:
        return np.zeros(R, dtype=np.int64)
    doppelt = np.concatenate([stehend, stehend], axis=1)
    idx = np.arange(2 * N)[None, :]
    letzte_falsch = np.maximum.accumulate(np.where(~doppelt, idx, -1), axis=1)
    return np.minimum((idx - letzte_falsch).max(axis=1), N)


def messe(pos, v, L: int, vmax: int, p: float, rng, T: int):
    """Läuft T Schritte weiter und misst. Rückgabe: dict mit J, f0, q (je Start), pos, v (Endzustand)."""
    R, N = pos.shape
    summe_v = np.zeros(R)
    summe_steht = np.zeros(R)
    qs = []
    for t in range(T):
        pos, v = NS.schritt(pos, v, L, vmax, p, rng)
        summe_v += v.sum(axis=1)
        summe_steht += (v == 0).sum(axis=1)
        if t % SCHNAPPSCHUSS == 0:
            qs.append(laengste_folge(v == 0))
    J = summe_v / T / L
    f0 = summe_steht / T / N if N > 0 else np.zeros(R)
    q = np.mean(np.array(qs), axis=0) if qs else np.zeros(R)
    return {"J": J, "f0": f0, "q": q, "pos": pos, "v": v}


def zelle(L: int, N: int, p: float, vmax: int, starts: int, T0: int, T1: int, seed: int, start: str = "zufall"):
    """Eine Messzelle: `starts` unabhängige Läufe, T0 Schritte Einschwingen, T1 Schritte Messen. `start` in {"zufall", "gleichmaessig", "block"}.
    Rückgabe: Mittel und Standardfehler von J, Mittel von f0 und q (über die Starts)."""
    rng = VecSplitMix64(seed)
    pos, v = anfangszustand(start, rng, starts, L, N, vmax)
    pos, v = NS.laufe(pos, v, L, vmax, p, rng, T0)
    m = messe(pos, v, L, vmax, p, rng, T1)
    return {"N": N, "rho": N / L, "J": float(m["J"].mean()), "J_se": standardfehler(m["J"]), "f0": float(m["f0"].mean()), "q": float(m["q"].mean())}


def anfangszustand(start: str, rng, starts: int, L: int, N: int, vmax: int):
    if start == "zufall":
        return NS.start_zufall(rng, starts, L, N)
    if start == "gleichmaessig":
        return NS.start_gleichmaessig(starts, L, N, vmax)
    if start == "block":
        return NS.start_block(starts, L, N)
    raise ValueError(f"unbekannter Anfangszustand: {start}")


def fundamentaldiagramm(L: int, Ns, p: float, vmax: int, starts: int, T0: int, T1: int, basis: int, start: str = "zufall"):
    """Fluss je Dichte: eine Messzelle je Fahrzeugzahl; der Zufalls-Seed jeder Zelle kommt aus (basis, p in Hundertstel, L, N, v_max)."""
    return [zelle(L, int(N), p, vmax, starts, T0, T1, zelle_seed(basis, int(round(p * 100)), L, int(N), vmax), start) for N in Ns]


def fenster(L: int, N: int, p: float, vmax: int, starts: int, anzahl: int, breite: int, seed: int, start: str):
    """Fluss und Stau-Anteil je Fenster zu `breite` Schritten, ab dem Anfangszustand `start` (ohne Einschwingen): Liste von (J, J_se, f0)."""
    rng = VecSplitMix64(seed)
    pos, v = anfangszustand(start, rng, starts, L, N, vmax)
    ergebnis = []
    for _ in range(anzahl):
        m = messe(pos, v, L, vmax, p, rng, breite)
        pos, v = m["pos"], m["v"]
        ergebnis.append((float(m["J"].mean()), standardfehler(m["J"]), float(m["f0"].mean())))
    return ergebnis


def erster_halt(L: int, N: int, p: float, vmax: int, starts: int, grenze: int, seed: int, start: str):
    """Je Start der erste Schritt (ab 1), nach dem ein Fahrzeug mit v = 0 steht; 0, wenn bis `grenze` kein Fahrzeug stand.

    Bei zufälligem Start mit v = 0 stehen Fahrzeuge schon am Anfang; gezählt wird erst ab dem ersten Schritt."""
    rng = VecSplitMix64(seed)
    pos, v = anfangszustand(start, rng, starts, L, N, vmax)
    erster = np.zeros(starts, dtype=np.int64)
    offen = np.ones(starts, dtype=bool)
    for t in range(1, grenze + 1):
        pos, v = NS.schritt(pos, v, L, vmax, p, rng)
        steht = (v == 0).any(axis=1) if N > 0 else np.zeros(starts, dtype=bool)
        neu = offen & steht
        erster[neu] = t
        offen &= ~steht
        if not offen.any():
            break
    return erster
