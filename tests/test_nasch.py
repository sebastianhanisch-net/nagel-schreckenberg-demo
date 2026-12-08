"""Nagel-Schreckenberg: Handrechnungen (Bremswelle, Stau aus dem Nichts), der vektorisierte Schritt gegen eine getrennte Listen-Schleife, Eigenschaften, Randfälle, Gegenproben."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import nsr_messung as M
import nsr_nasch as NS
from nsr_zufall import VecSplitMix64


def _schritt_liste(x, v, L, vmax, bremsen):
    """Zweiter Rechenweg: ein Schritt in Python-Listen, Fahrzeug für Fahrzeug (x aufsteigend, Fahrzeug i + 1 fährt vor Fahrzeug i)."""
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


def _vec(x, v, L, vmax, bremsen):
    n = len(x)
    b = np.zeros((1, n), dtype=bool)
    for i in bremsen:
        b[0, i] = True
    pos, vv = NS.schritt_mit_bremsen(np.array([x]), np.array([v]), L, vmax, b)
    return [int(a) for a in pos[0]], [int(a) for a in vv[0]]


def test_handrechnung_bremswelle_laeuft_um_den_ring():
    """L = 12, Fahrzeuge bei 0, 4, 8 mit v = 3 (v_max = 5): das mittlere trödelt im ersten Schritt; nach 4 Schritten ([12, 15, 19], [4, 2, 3]), Summe der Geschwindigkeiten 9 = L - N."""
    x, v = [0, 4, 8], [3, 3, 3]
    erwartet = [([3, 6, 11], [3, 2, 3]), ([5, 9, 14], [2, 3, 3]), ([8, 13, 16], [3, 4, 2]), ([12, 15, 19], [4, 2, 3])]
    for t, (ex, ev) in enumerate(erwartet):
        x, v = _vec(x, v, 12, 5, {1} if t == 0 else set())
        assert (x, v) == (ex, ev), t
    assert sum(v) == 9
    assert Fraction(sum(v), 12) == Fraction(min(5 * 3, 12 - 3), 12)


def test_handrechnung_stau_aus_dem_nichts():
    """L = 12, Abstand 3, alle v = 2: ohne Trödeln fährt jedes Fahrzeug mit 2; Fahrzeug 0 trödelt im Schritt 1, Fahrzeug 3 (Lücke 1, v = 1) im Schritt 2 und steht."""
    x0, v0 = [0, 3, 6, 9], [2, 2, 2, 2]
    x, v = list(x0), list(v0)
    for _ in range(50):
        x, v = _vec(x, v, 12, 5, set())
        assert min(v) == 2
    x, v = _vec(x0, v0, 12, 5, {0})
    assert (x, v) == ([1, 5, 8, 11], [1, 2, 2, 2])
    x, v = _vec(x, v, 12, 5, {3})
    assert (x, v) == ([3, 7, 10, 11], [2, 2, 2, 0])


def test_wahrscheinlichkeit_dass_nach_zwei_schritten_ein_fahrzeug_steht():
    """Aufzählung aller 2^8 Bremsmuster gegen die geschlossene Form 1 - sum P(Muster1) (1-p)^k (k = nicht gebremste Fahrzeuge mit gebremstem Fahrzeug davor); bei p = 1/2 gleich 15/32."""
    x0, v0 = [0, 3, 6, 9], [2, 2, 2, 2]

    def aufzaehlung(p):
        ges = Fraction(0)
        for m1, m2 in itertools.product(range(16), repeat=2):
            b1 = {i for i in range(4) if (m1 >> i) & 1}
            b2 = {i for i in range(4) if (m2 >> i) & 1}
            x, v = _vec(x0, v0, 12, 5, b1)
            x, v = _vec(x, v, 12, 5, b2)
            if min(v) == 0:
                ges += p ** (len(b1) + len(b2)) * (1 - p) ** (8 - len(b1) - len(b2))
        return ges

    def formel(p):
        ges = Fraction(0)
        for m1 in range(16):
            b1 = {i for i in range(4) if (m1 >> i) & 1}
            k = sum(1 for i in range(4) if i not in b1 and ((i + 1) % 4) in b1)
            ges += p ** len(b1) * (1 - p) ** (4 - len(b1)) * (1 - p) ** k
        return 1 - ges

    for p in (Fraction(1, 10), Fraction(3, 10), Fraction(1, 2)):
        assert aufzaehlung(p) == formel(p)
    assert aufzaehlung(Fraction(1, 2)) == Fraction(15, 32)
    assert aufzaehlung(Fraction(0)) == 0
    assert round(float(aufzaehlung(Fraction(1, 10))), 6) == 0.035838
    assert round(float(aufzaehlung(Fraction(3, 10))), 6) == 0.244062


def test_vektorisierter_schritt_gleicht_der_listenschleife_auf_200_zufallszustaenden():
    rng = np.random.default_rng(11)
    for _ in range(200):
        L = int(rng.integers(5, 40))
        N = int(rng.integers(1, L))
        vmax = int(rng.integers(1, 6))
        x = sorted(int(a) for a in rng.choice(L, size=N, replace=False))
        v = [int(rng.integers(0, vmax + 1)) for _ in range(N)]
        # v darf nicht größer als die Lücke sein, sonst ist der Zustand nicht erreichbar; der Schritt bremst ohnehin auf die Lücke
        bremsen = {i for i in range(N) if rng.random() < 0.4}
        assert _vec(x, v, L, vmax, bremsen) == _schritt_liste(x, v, L, vmax, bremsen)


def test_ohne_troedeln_ist_regel_184_bei_vmax_1():
    """v_max = 1, p = 0: ein Fahrzeug fährt genau dann, wenn die Zelle vor ihm frei ist (Fahrzeugbewegung der Regel 184, getrennt gerechnet)."""
    rng = np.random.default_rng(3)
    for _ in range(100):
        L = int(rng.integers(3, 30))
        N = int(rng.integers(1, L))
        plaetze = sorted(int(a) for a in rng.choice(L, size=N, replace=False))
        pos, v = np.array([plaetze]), np.zeros((1, N), dtype=np.int64)
        besetzt = set(plaetze)
        erwartet = sorted(((x + 1) % L if (x + 1) % L not in besetzt else x) for x in plaetze)
        pos2, _ = NS.schritt_mit_bremsen(pos, v, L, 1, np.zeros((1, N), dtype=bool))
        assert sorted(int(a) % L for a in pos2[0]) == erwartet


@pytest.mark.parametrize("L,N,vmax,p", [(30, 7, 5, 0.3), (50, 25, 5, 0.5), (40, 3, 3, 0.1), (17, 16, 5, 0.5), (25, 1, 5, 0.5), (12, 6, 1, 0.5)])
def test_eigenschaften_keine_kollision_keine_ueberholung_fahrzeugzahl_erhalten(L, N, vmax, p):
    rng = VecSplitMix64(9)
    pos, v = NS.start_zufall(rng, 20, L, N)
    for _ in range(500):
        pos, v = NS.schritt(pos, v, L, vmax, p, rng)
        assert (NS.luecken(pos, L) >= 0).all()                                # nie in das Fahrzeug davor hinein
        assert (np.diff(pos, axis=1) > 0).all()                                # Reihenfolge erhalten
        assert (pos[:, 0] + L > pos[:, -1]).all() or N == 1
        assert (v >= 0).all() and (v <= vmax).all()
        assert all(len(set(r % L)) == N for r in pos)                          # verschiedene Zellen, Zahl erhalten


def test_fluss_bei_vmax_1_nie_ueber_einhalb_und_j_waechst_mit_vmax():
    """J <= 1/2 bei v_max = 1; J nicht abnehmend in v_max (gleiche Zelle, gleiche Zufalls-Seeds, Band 4 Standardfehler); J(p = 0) >= J(p > 0)."""
    L, N = 100, 20
    j = {}
    for vmax in (1, 2, 3, 4, 5):
        c = M.zelle(L, N, 0.3, vmax, 40, 1000, 1000, 77)
        j[vmax] = (c["J"], c["J_se"])
    assert j[1][0] <= 0.5
    for a, b in zip(range(1, 5), range(2, 6)):
        assert j[b][0] >= j[a][0] - 4 * math.hypot(j[a][1], j[b][1])
    j0 = M.zelle(L, N, 0.0, 5, 40, 1000, 1000, 77)["J"]
    assert j0 >= j[5][0]


def test_randfaelle():
    L = 12
    # N = 0
    pos, v = NS.start_zufall(VecSplitMix64(1), 3, L, 0)
    pos2, v2 = NS.schritt(pos, v, L, 5, 0.5, VecSplitMix64(2))
    assert pos2.shape == (3, 0) and v2.shape == (3, 0)
    # N = 1: freie Fahrt, Lücke L - 1; v steigt bis v_max
    pos, v = np.array([[0]]), np.array([[0]])
    for t in range(1, 8):
        pos, v = NS.schritt(pos, v, L, 5, 0.0, VecSplitMix64(1))
        assert v[0, 0] == min(t, 5)
    # N = L: voller Ring, kein Fahrzeug fährt
    pos, v = NS.start_block(1, L, L)
    pos2, v2 = NS.schritt(pos, v, L, 5, 0.0, VecSplitMix64(1))
    assert (v2 == 0).all() and (pos2 == pos).all()
    # N = L - 1: eine freie Zelle, höchstens ein Fahrzeug fährt je Schritt
    pos, v = NS.start_block(1, L, L - 1)
    for _ in range(30):
        pos, v = NS.schritt(pos, v, L, 5, 0.0, VecSplitMix64(1))
        assert (v > 0).sum() <= 1
    # L = 2, N = 1
    pos, v = NS.schritt(np.array([[0]]), np.array([[0]]), 2, 5, 0.0, VecSplitMix64(1))
    assert v[0, 0] == 1
    # p = 1: jedes fahrende Fahrzeug wird jedes Mal langsamer; ein stehendes Fahrzeug bleibt bei v = 0 (v nie negativ)
    pos, v = NS.start_gleichmaessig(1, L, 3, 0)
    for _ in range(20):
        pos, v = NS.schritt(pos, v, L, 5, 1.0, VecSplitMix64(1))
        assert (v == 0).all()


def test_rho_ein_sechstel_ohne_troedeln_gibt_5_sechstel():
    """L = 60, N = 10 (ρ = 1/6), v_max = 5, p = 0: aus dem gleichmäßigen Start Fluss genau 5/6 (jedes Fahrzeug mit v = 5, Lücke 5)."""
    pos, v = NS.start_gleichmaessig(1, 60, 10, 5)
    for _ in range(20):
        pos, v = NS.schritt(pos, v, 60, 5, 0.0, VecSplitMix64(1))
        assert Fraction(int(v.sum()), 60) == Fraction(5, 6)


def test_zyklusmittel_ohne_troedeln_gleicht_min_5n_l_minus_n_durch_l_als_bruch():
    """Alle Starts mit v = 0 auf Ringen bis 10 Zellen (ein Fahrzeug in Zelle 0, Drehsymmetrie): das Zyklusmittel des Flusses ist min(5N, L - N)/L als exakter Bruch."""
    for L in range(3, 11):
        for N in range(1, L):
            ziel = Fraction(min(5 * N, L - N), L)
            for plaetze in itertools.combinations(range(L), N):
                if plaetze[0] != 0:
                    continue
                pos, v = np.array([plaetze]), np.zeros((1, N), dtype=np.int64)
                gesehen, summen, t = {}, [], 0
                while True:
                    key = (tuple(int(a) % L for a in pos[0]), tuple(int(a) for a in v[0]))
                    if key in gesehen:
                        z = summen[gesehen[key]:]
                        mittel = Fraction(sum(z), len(z) * L)
                        break
                    gesehen[key] = t
                    pos, v = NS.schritt_mit_bremsen(pos, v, L, 5, np.zeros((1, N), dtype=bool))
                    summen.append(int(v.sum()))
                    t += 1
                assert mittel == ziel, (L, N, plaetze)


def test_gegenprobe_gleichmaessiger_start_haelt_bei_p0_und_rho_bis_halb_nie_an():
    """Abstand d = 2 bis 10 auf L = 120: kein Fahrzeug steht je. Gegenprobe: zufälliger Start hält an (Anfangsstau), und bei N > L/2 stehen mindestens 2N - L Fahrzeuge (L = 5 bis 9, alle Starts mit v = 0)."""
    for d in range(2, 11):
        Lr = 120
        N = Lr // d
        pos, v = NS.start_gleichmaessig(1, Lr, N, min(5, d - 1))
        for _ in range(400):
            pos, v = NS.schritt(pos, v, Lr, 5, 0.0, VecSplitMix64(1))
            assert v.min() > 0, d
    rng = VecSplitMix64(5)
    pos, v = NS.start_zufall(rng, 30, 200, 60)
    pos, v = NS.laufe(pos, v, 200, 5, 0.0, rng, 1000)
    assert (v == 0).any()                                           # bei zufälligem Start bleibt ein Anfangsstau
    for L in range(5, 10):
        for N in range(L // 2 + 1, L):
            for plaetze in itertools.combinations(range(L), N):
                if plaetze[0] != 0:
                    continue
                pos, v = np.array([plaetze]), np.zeros((1, N), dtype=np.int64)
                for _ in range(3 * L):
                    pos, v = NS.schritt(pos, v, L, 5, 0.0, VecSplitMix64(1))
                    assert (v == 0).sum() >= 2 * N - L
