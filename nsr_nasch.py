"""Nagel-Schreckenberg-Modell auf dem Ring (parallele Aktualisierung, eigene Kopie dieser Demo).

Zustand: `pos` (Starts, N) mit den Positionen der Fahrzeuge in Fahrtrichtung geordnet und NICHT auf den Ring zurückgefaltet (Fahrzeug i + 1 liegt vor
Fahrzeug i, das erste Fahrzeug liegt um L hinter dem letzten gedacht vor dem letzten); `v` (Starts, N) die Geschwindigkeiten 0 bis v_max. Alle Starts laufen
unabhängig und gleichzeitig (eine Achse für Wiederholungen statt einer äußeren Schleife). Jede Regel ist eine eigene Funktion:
(1) `beschleunigen`, (2) `abbremsen` auf die Lücke, (3) `troedeln` (v - 1, nur wenn v > 0), (4) `fahren`. v_max = 1 und p = 0 ist Regel 184."""

import numpy as np


def luecken(pos, L: int):
    """Freie Zellen zwischen jedem Fahrzeug und dem davor fahrenden (zyklisch), Form wie `pos`."""
    if pos.shape[-1] == 0:
        return pos.copy()
    vor = np.roll(pos, -1, axis=-1)
    vor[..., -1] += L
    return vor - pos - 1


def beschleunigen(v, vmax: int):
    """Regel 1: v <- min(v + 1, v_max)."""
    return np.minimum(v + 1, vmax)


def abbremsen(v, luecke):
    """Regel 2: v <- min(v, Lücke): nie in das Fahrzeug davor hinein."""
    return np.minimum(v, luecke)


def troedeln(v, bremsen):
    """Regel 3: wer trödelt (bremsen = True) und fährt (v > 0), wird um 1 langsamer; ein stehendes Fahrzeug bleibt stehen (v wird nie negativ)."""
    return v - (bremsen & (v > 0))


def fahren(pos, v):
    """Regel 4: jedes Fahrzeug fährt v Zellen."""
    return pos + v


def schritt_mit_bremsen(pos, v, L: int, vmax: int, bremsen):
    """Ein Schritt mit VORGEGEBENEN Bremsentscheidungen `bremsen` (bool, Form wie `v`); Grundlage der Handrechnungen und der Orakel-Tests."""
    v = beschleunigen(v, vmax)
    v = abbremsen(v, luecken(pos, L))
    v = troedeln(v, bremsen)
    return fahren(pos, v), v


def schritt(pos, v, L: int, vmax: int, p: float, rng):
    """Ein Schritt mit Zufall: jedes Fahrzeug trödelt mit Wahrscheinlichkeit p (eine Zahl je Fahrzeug und Schritt aus `rng.random`); bei p = 0 wird nichts gezogen."""
    if p > 0:
        bremsen = rng.random(v.shape) < p
    else:
        bremsen = np.zeros(v.shape, dtype=bool)
    return schritt_mit_bremsen(pos, v, L, vmax, bremsen)


def laufe(pos, v, L: int, vmax: int, p: float, rng, schritte: int):
    """`schritte` Schritte ohne Aufzeichnung (Einschwingen)."""
    for _ in range(schritte):
        pos, v = schritt(pos, v, L, vmax, p, rng)
    return pos, v


# --- Anfangszustände ------------------------------------------------------------------------------------------------------------------------

def start_zufall(rng, starts: int, L: int, N: int):
    """N verschiedene zufällige Plätze je Start (gleichverteilt unter allen Auswahlen), v = 0."""
    if N == 0:
        return np.zeros((starts, 0), dtype=np.int64), np.zeros((starts, 0), dtype=np.int64)
    u = rng.random((starts, L))
    pos = np.sort(np.argsort(u, axis=1, kind="stable")[:, :N], axis=1).astype(np.int64)
    return pos, np.zeros((starts, N), dtype=np.int64)


def start_gleichmaessig(starts: int, L: int, N: int, v0: int):
    """Fahrzeug i in Zelle floor(i L / N), Geschwindigkeit v0 (der gleiche Zustand in allen Starts)."""
    basis = (np.arange(N, dtype=np.int64) * L) // max(N, 1)
    return np.repeat(basis[None, :], starts, axis=0), np.full((starts, N), v0, dtype=np.int64)


def start_block(starts: int, L: int, N: int):
    """N Fahrzeuge in den Zellen 0 bis N - 1, v = 0 (ein Stau am Anfang)."""
    return np.repeat(np.arange(N, dtype=np.int64)[None, :], starts, axis=0), np.zeros((starts, N), dtype=np.int64)
