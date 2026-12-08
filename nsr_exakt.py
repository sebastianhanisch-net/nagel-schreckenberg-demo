"""Exakter Fluss auf dem kleinen Ring für v_max = 1 (Markow-Kette über die Menge der besetzten Zellen).

Bei v_max = 1 steht der Zustand im Besetzungsmuster: jedes Fahrzeug mit freier Zelle davor fährt mit Wahrscheinlichkeit q = 1 - p, unabhängig von den anderen.
Die stationäre Verteilung pi löst (P - I) pi = 0 mit der Nebenbedingung sum(pi) = 1 (dünn besetzte Matrix, `scipy.sparse.linalg.spsolve`); der Fluss ist
J = q E[Zahl der Fahrzeuge mit freier Zelle davor] / L. Die Formel des unendlichen Rings (Schadschneider und Schreckenberg, aus der Literatur, Zusammenfassung gelesen)
steht daneben: J = (1 - sqrt(1 - 4 q rho (1 - rho))) / 2."""

import itertools
import math

import numpy as np

MAX_L_LIVE = 14


def formel_unendlich(rho: float, p: float) -> float:
    """Fluss des unendlichen Rings bei v_max = 1: (1 - sqrt(1 - 4 q rho (1 - rho))) / 2 mit q = 1 - p (aus der Literatur; Stufe K, nicht selbst bewiesen)."""
    q = 1.0 - p
    return (1.0 - math.sqrt(max(0.0, 1.0 - 4.0 * q * rho * (1.0 - rho)))) / 2.0


def uebergangsmatrix(L: int, N: int, p: float):
    """Dünn besetzte Übergangsmatrix P (Spalte k = Übergänge aus Zustand k), Zahl der fahrbereiten Fahrzeuge je Zustand."""
    from scipy import sparse

    zustaende = [sum(1 << i for i in c) for c in itertools.combinations(range(L), N)]
    index = {s: k for k, s in enumerate(zustaende)}
    q = 1.0 - p
    zeilen, spalten, werte = [], [], []
    bereit = np.zeros(len(zustaende))
    maske = (1 << L) - 1
    for s, k in index.items():
        vor = ((s >> 1) | ((s & 1) << (L - 1))) & maske           # Bit i = Besetzung der Zelle i + 1
        fahrer = [i for i in range(L) if (s >> i) & 1 and not (vor >> i) & 1]
        bereit[k] = len(fahrer)
        for r in range(len(fahrer) + 1):
            for teil in itertools.combinations(fahrer, r):
                t = s
                for i in teil:
                    t ^= 1 << i
                for i in teil:
                    t |= 1 << ((i + 1) % L)
                zeilen.append(index[t])
                spalten.append(k)
                werte.append(q ** r * p ** (len(fahrer) - r))
    n = len(zustaende)
    return sparse.csr_matrix((werte, (zeilen, spalten)), shape=(n, n)), bereit


def exakter_fluss(L: int, N: int, p: float) -> dict:
    """Exakter stationärer Fluss J (Fahrzeuge je Zelle und Schritt) auf dem Ring mit L Zellen und N Fahrzeugen bei v_max = 1 und Trödelwahrscheinlichkeit 0 < p < 1.

    Für p = 0 ist die stationäre Verteilung nicht eindeutig (jeder Zyklus der festen Dynamik ist eine eigene); p = 1 gibt J = 0. Beides ist hier kein gültiger Aufruf.
    Rückgabe: J, Zahl der Zustände, Rest max |P pi - pi| (Güte der Lösung)."""
    if not 0.0 < p < 1.0:
        raise ValueError("exakter Fluss nur für 0 < p < 1")
    if not 0 <= N <= L:
        raise ValueError("N muss zwischen 0 und L liegen")
    if N in (0, L):
        return {"J": 0.0, "zustaende": 1, "rest": 0.0}
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    P, bereit = uebergangsmatrix(L, N, p)
    n = P.shape[0]
    A = (P - sparse.identity(n, format="csr")).tolil()
    A[n - 1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    pi = spsolve(A.tocsc(), b)
    J = float((1.0 - p) * (pi @ bereit) / L)
    return {"J": J, "zustaende": n, "rest": float(np.abs(P @ pi - pi).max())}
