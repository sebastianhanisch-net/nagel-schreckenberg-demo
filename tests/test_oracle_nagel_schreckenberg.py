"""Orakel-Tests (DEMO-PLAYBOOK §12): jede Kernroutine gegen einen ANDEREN Rechenweg.

* Exakter Fluss bei v_max = 1 (`nsr_exakt`, dünne Matrix über Besetzungsmuster) gegen eine dichte Übergangsmatrix, die den NaSch-Schritt aus der Listenschleife für ALLE Bremsmuster aufzählt
  (6 Zellen), gegen die Simulation (Band 5 Standardfehler) und gegen die Formel des unendlichen Rings (Näherung, Band).
* Exakte Verteilung bei v_max = 2 (Zustand = Positionen und Geschwindigkeiten, Aufzählung aller Bremsmuster) gegen die Simulation: Fluss und Stau-Anteil (Handbeispiel F).
* Freier Ast: ein einzelnes Fahrzeug hat im stationären Zustand v = v_max mit Wahrscheinlichkeit 1 - p, also J = (v_max - p)/L (exakt).
* Fluss bei p = 0 gegen min(v_max rho, 1 - rho) in der Simulation (andere Anfangszustände als die Aufzählung)."""

import itertools
import math

import numpy as np
import pytest

import nsr_exakt as EX
import nsr_messung as M
import nsr_nasch as NS
from nsr_zufall import VecSplitMix64


def _schritt_liste(x, v, L, vmax, bremsen):
    N = len(x)
    neu_v = []
    for i in range(N):
        vorn = x[(i + 1) % N] + (L if i == N - 1 else 0)
        luecke = vorn - x[i] - 1
        w = min(v[i] + 1, vmax, luecke)
        if i in bremsen and w > 0:
            w -= 1
        neu_v.append(w)
    return [x[i] + neu_v[i] for i in range(N)], neu_v


def _stationaer(P):
    """Stationäre Verteilung einer dichten Übergangsmatrix P (Spalte k = Übergänge aus Zustand k): (P - I) pi = 0 und sum(pi) = 1 als kleinste-Quadrate-Aufgabe."""
    n = P.shape[0]
    A = np.vstack([P - np.eye(n), np.ones((1, n))])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    return pi


def _exakt_aufzaehlung_vmax1(L, N, p):
    """Fluss bei v_max = 1: Zustand = Besetzungsmuster; Übergänge durch Aufzählung ALLER Teilmengen von Fahrzeugen, die trödeln (auch der nicht fahrbereiten)."""
    zustaende = list(itertools.combinations(range(L), N))
    index = {s: k for k, s in enumerate(zustaende)}
    P = np.zeros((len(zustaende), len(zustaende)))
    erw_v = np.zeros(len(zustaende))
    for s, k in index.items():
        for r in range(N + 1):
            for B in itertools.combinations(range(N), r):
                w = p ** r * (1 - p) ** (N - r)
                x2, v2 = _schritt_liste(list(s), [0] * N, L, 1, set(B))
                P[index[tuple(sorted(a % L for a in x2))], k] += w
                erw_v[k] += w * sum(v2)
    pi = _stationaer(P)
    return float(pi @ erw_v) / L


@pytest.mark.parametrize("L,N,p", [(6, 3, 0.3), (6, 2, 0.5), (6, 4, 0.2), (5, 2, 0.7), (7, 3, 0.4)])
def test_exakter_fluss_vmax1_gleicht_der_aufzaehlung_aller_bremsmuster(L, N, p):
    assert EX.exakter_fluss(L, N, p)["J"] == pytest.approx(_exakt_aufzaehlung_vmax1(L, N, p), abs=1e-10)


def test_exakter_fluss_handrechnung_l4_n2_p_halb_ist_3_durch_16():
    """Zwei Zustände (abwechselnd G, benachbart P): G -> G mit 1/2, G -> P mit 1/2, P -> G mit 1/2, P -> P mit 1/2, also pi = (1/2, 1/2); J = q (pi_G 2 + pi_P 1)/L = 0,5 (1 + 0,5)/4 = 3/16."""
    assert EX.exakter_fluss(4, 2, 0.5)["J"] == pytest.approx(3 / 16, abs=1e-12)


def test_exakter_fluss_rest_der_loesung_ist_klein_und_ungueltige_p_werden_abgelehnt():
    assert EX.exakter_fluss(12, 6, 0.5)["rest"] < 1e-12
    for p in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            EX.exakter_fluss(8, 4, p)
    assert EX.exakter_fluss(8, 0, 0.5)["J"] == 0.0 and EX.exakter_fluss(8, 8, 0.5)["J"] == 0.0     # leerer und voller Ring


def test_exakter_fluss_gegen_formel_und_gegen_simulation():
    """Exakt gegen die Formel des unendlichen Rings (Näherung: kleiner Ring weicht ab, Abstand schrumpft mit L) und gegen die Simulation."""
    p = 0.5
    abstand = {}
    for L in (8, 10, 12, 14):
        abstand[L] = EX.exakter_fluss(L, L // 2, p)["J"] - EX.formel_unendlich(0.5, p)
    assert abs(EX.formel_unendlich(0.5, p) - (1 - math.sqrt(p)) / 2) < 1e-15
    assert all(a > 0 for a in abstand.values())
    assert abstand[8] > abstand[10] > abstand[12] > abstand[14]
    for N in (3, 5, 7, 9):
        assert abs(EX.exakter_fluss(14, N, 0.3)["J"] - EX.formel_unendlich(N / 14, 0.3)) < 0.03
    for L, N, pp in ((10, 5, 0.5), (12, 3, 0.3), (8, 6, 0.2)):
        sim = M.zelle(L, N, pp, 1, 200, 300, 2000, 99)
        assert abs(sim["J"] - EX.exakter_fluss(L, N, pp)["J"]) < 5 * sim["J_se"] + 1e-4


def test_formel_bei_p0_ist_regel_184_und_maximum_bei_einhalb():
    for rho in (0.1, 0.3, 0.5, 0.7, 0.9):
        assert EX.formel_unendlich(rho, 0.0) == pytest.approx(min(rho, 1 - rho), abs=1e-12)
    assert EX.formel_unendlich(0.5, 0.3) == pytest.approx((1 - math.sqrt(0.3)) / 2)


def _exakt_nasch(L, N, vmax, p):
    """Handbeispiel F: Zustand = (Position mod L, Geschwindigkeit) je Fahrzeug, erreichbar vom gleichmäßigen Start mit v = 0; Übergänge über alle Teilmengen der fahrbereiten Fahrzeuge."""
    start = tuple((i * L // N, 0) for i in range(N))
    idx, liste, kanten = {start: 0}, [start], []
    k = 0
    while k < len(liste):
        s = liste[k]
        x = [a for a, _ in s]
        v = [b for _, b in s]
        vor = [min(v[i] + 1, vmax, (x[(i + 1) % N] + (L if i == N - 1 else 0)) - x[i] - 1) for i in range(N)]
        beweglich = [i for i in range(N) if vor[i] > 0]
        for r in range(len(beweglich) + 1):
            for teil in itertools.combinations(beweglich, r):
                w = list(vor)
                for i in teil:
                    w[i] -= 1
                t = tuple(sorted(((x[i] + w[i]) % L, w[i]) for i in range(N)))
                if t not in idx:
                    idx[t] = len(liste)
                    liste.append(t)
                kanten.append((idx[t], k, p ** r * (1 - p) ** (len(beweglich) - r)))
        k += 1
    n = len(liste)
    P = np.zeros((n, n))
    for a, b, w in kanten:
        P[a, b] += w
    pi = _stationaer(P)
    sv = np.array([sum(b for _, b in s) for s in liste], dtype=float)
    z0 = np.array([sum(1 for _, b in s if b == 0) for s in liste], dtype=float)
    return n, float(pi @ sv) / L, float(pi @ z0) / N


def test_exakte_verteilung_vmax2_gleicht_der_simulation():
    n, J, f0 = _exakt_nasch(10, 3, 2, 0.3)
    assert n > 100
    sim = M.zelle(10, 3, 0.3, 2, 300, 300, 3000, 20261208)
    assert abs(sim["J"] - J) < 5 * sim["J_se"] + 1e-4
    # Stau-Anteil: gemessen mit demselben Zeitmittel über die Starts (Standardfehler über die Starts)
    rng = VecSplitMix64(5)
    pos, v = NS.start_zufall(rng, 300, 10, 3)
    pos, v = NS.laufe(pos, v, 10, 2, 0.3, rng, 300)
    m = M.messe(pos, v, 10, 2, 0.3, rng, 3000)
    assert abs(m["f0"].mean() - f0) < 5 * M.standardfehler(m["f0"]) + 1e-4


def test_ohne_troedeln_ist_der_exakte_fluss_min_vmax_n_l_minus_n():
    n, J, f0 = _exakt_nasch(10, 3, 2, 1e-12)
    assert J == pytest.approx(min(2 * 3, 10 - 3) / 10, abs=1e-6)
    assert f0 == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("vmax,p", [(2, 0.1), (2, 0.3), (5, 0.1), (5, 0.3)])
def test_freier_ast_ein_fahrzeug_hat_fluss_vmax_minus_p_durch_l(vmax, p):
    n, J, f0 = _exakt_nasch(12, 1, vmax, p)
    assert J == pytest.approx((vmax - p) / 12, abs=1e-9)
    sim = M.zelle(12, 1, p, vmax, 400, 200, 2000, 5)
    assert abs(sim["J"] - (vmax - p) / 12) < 5 * sim["J_se"] + 1e-4


@pytest.mark.parametrize("vmax,N,start", [(5, 10, "gleichmaessig"), (5, 20, "block"), (3, 30, "gleichmaessig"), (5, 60, "zufall"), (1, 25, "gleichmaessig"), (2, 80, "gleichmaessig")])
def test_fluss_ohne_troedeln_gleicht_der_formel_in_der_simulation(vmax, N, start):
    """L = 120, p = 0, nach genug Einschwingschritten: J = min(v_max rho, 1 - rho) bei gleichmäßigem und Block-Start; bei zufälligem Start (Anfangsstau) höchstens die Formel."""
    L = 120
    c = M.zelle(L, N, 0.0, vmax, 8, 3000, 1000, 17, start)
    formel = min(vmax * N / L, 1 - N / L)
    if start == "zufall":
        assert c["J"] <= formel + 1e-9
    else:
        assert c["J"] == pytest.approx(formel, abs=0.01)
