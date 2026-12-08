"""Regel 184 auf dem Ring (eigene Kopie dieser Demo; nichts aus anderen Demos importiert).

Zellen sind leer (0) oder von einem Fahrzeug besetzt (1); die Fahrzeuge fahren nach rechts (wachsender Index), der Ring ist periodisch, alle Zellen werden
gleichzeitig aktualisiert. Die Regel ist die Wolfram-Nummer 184: die Tabelle (links, Mitte, rechts) -> neue Mitte steht in `TABELLE_184`.
Ein Fahrzeug fährt genau dann, wenn die Zelle vor ihm frei ist; `fahrer` zählt diese Fahrzeuge (Fluss in Fahrzeugen je Schritt)."""

import numpy as np

WOLFRAM = 184


def tabelle(nummer: int = WOLFRAM) -> dict:
    """Die acht Zeilen der Regel mit der Wolfram-Nummer `nummer`: (links, Mitte, rechts) -> neue Mitte (Bit 4l + 2c + r der Nummer)."""
    return {(l, c, r): (nummer >> (4 * l + 2 * c + r)) & 1 for l in (0, 1) for c in (0, 1) for r in (0, 1)}


TABELLE_184 = tabelle(WOLFRAM)


def schritt(zellen, nummer: int = WOLFRAM):
    """Ein Schritt der Wolfram-Regel `nummer` auf dem Ring; `zellen` ist 1D (L) oder 2D (Starts, L), Werte 0/1."""
    z = np.asarray(zellen, dtype=np.int64)
    links = np.roll(z, 1, axis=-1)
    rechts = np.roll(z, -1, axis=-1)
    return ((nummer >> (4 * links + 2 * z + rechts)) & 1).astype(np.int64)


def fahrer(zellen):
    """Zahl der Fahrzeuge, die im nächsten Schritt fahren (besetzte Zelle mit freier Zelle davor), über die letzte Achse."""
    z = np.asarray(zellen, dtype=np.int64)
    return (z * (1 - np.roll(z, -1, axis=-1))).sum(axis=-1)


def simuliere(zellen0, schritte: int):
    """`schritte` Schritte ab `zellen0` (1D oder 2D). Rückgabe: Raum-Zeit-Feld (..., schritte + 1, L) einschließlich Anfangszustand und
    Zahl der fahrenden Fahrzeuge je Schritt (..., schritte): Eintrag t ist die Zahl der Fahrer im Zustand t, die im Schritt t -> t + 1 fahren."""
    z = np.asarray(zellen0, dtype=np.int64)
    felder = [z]
    fahrer_je_schritt = []
    for _ in range(schritte):
        fahrer_je_schritt.append(fahrer(z))
        z = schritt(z)
        felder.append(z)
    return np.stack(felder, axis=-2), np.stack(fahrer_je_schritt, axis=-1)


# --- Anfangszustände ------------------------------------------------------------------------------------------------------------------------

def start_block(L: int, N: int):
    """N Fahrzeuge hintereinander in den Zellen 0 bis N - 1 (Stau am Anfang, davor leer)."""
    z = np.zeros(L, dtype=np.int64)
    z[:N] = 1
    return z


def start_abwechselnd(L: int, N: int):
    """N Fahrzeuge möglichst gleichmäßig verteilt: Fahrzeug i in Zelle floor(i L / N)."""
    z = np.zeros(L, dtype=np.int64)
    if N > 0:
        z[(np.arange(N) * L) // N] = 1
    return z


def start_zufall(L: int, N: int, rng, starts: int = 1):
    """`starts` Zufallszustände mit genau N besetzten Zellen (gleichverteilt unter allen Auswahlen), Form (starts, L)."""
    u = rng.random((starts, L))
    z = np.zeros((starts, L), dtype=np.int64)
    if N > 0:
        idx = np.argsort(u, axis=1, kind="stable")[:, :N]
        np.put_along_axis(z, idx, 1, axis=1)
    return z


# --- Kennzahlen -----------------------------------------------------------------------------------------------------------------------------

def fluss_formel(N: int, L: int) -> int:
    """Stationärer Fluss in Fahrzeugen je Schritt: min(N, L - N) (Dichte rho = N / L: je Zelle min(rho, 1 - rho))."""
    return min(N, L - N)


def einschwingzeit(fahrer_je_schritt, N: int, L: int) -> int:
    """Kleinstes t, ab dem in jedem beobachteten Schritt genau min(N, L - N) Fahrzeuge fahren (0, wenn von Anfang an)."""
    f = np.asarray(fahrer_je_schritt)
    t = np.arange(f.shape[-1])
    ergebnis = np.where(f != fluss_formel(N, L), t + 1, 0).max(axis=-1)
    return int(ergebnis) if f.ndim == 1 else ergebnis


def formel_einschwingzeit(N: int, L: int) -> int:
    """Beobachtung der Aufzählung bis L = 14 (kein Beweis): größte Einschwingzeit aller Zustände mit N Fahrzeugen ist min(N, L - N) - 1."""
    return min(N, L - N) - 1


def aufzaehlung_einschwingzeit(L: int) -> dict:
    """Größte Einschwingzeit je Fahrzeugzahl N über ALLE 2^L Zustände des Rings (bitweise, vektorisiert; L bis 14), beobachtet über 3 L Schritte."""
    maske = (1 << L) - 1
    zustand = np.arange(1 << L, dtype=np.int64)
    pop = np.zeros(1 << L, dtype=np.int64)
    for i in range(L):
        pop += (zustand >> i) & 1

    def vor(x):      # Bit i enthält das Bit i + 1 von x (die Zelle vor der Zelle i)
        return ((x >> 1) | ((x & 1) << (L - 1))) & maske

    def zurueck(x):  # Bit i enthält das Bit i - 1 von x
        return ((x << 1) | (x >> (L - 1))) & maske

    T = 3 * L
    bewegt = np.zeros((1 << L, T), dtype=np.int64)
    cur = zustand.copy()
    for t in range(T):
        mv = cur & ~vor(cur) & maske
        bm = np.zeros(1 << L, dtype=np.int64)
        for i in range(L):
            bm += (mv >> i) & 1
        bewegt[:, t] = bm
        cur = (cur & ~mv & maske) | zurueck(mv)
    ziel = np.minimum(pop, L - pop)
    schlecht = bewegt != ziel[:, None]
    letzte = np.where(schlecht, np.arange(T)[None, :], -1).max(axis=1) + 1
    ab_2l_exakt = bool(not schlecht[:, 2 * L:].any())
    return {"einschwing": {int(n): int(letzte[pop == n].max()) for n in range(1, L)}, "ab_2L_exakt": ab_2l_exakt}
