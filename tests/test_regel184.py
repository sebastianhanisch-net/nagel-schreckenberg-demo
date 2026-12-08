"""Regel 184: Handwerte, die Tabelle gegen die Fahrzeugbewegung, die Aufzählung aller Zustände gegen die Formel (Orakel gegen die Definition, nicht gegen die eigene Funktion)."""

import itertools

import numpy as np
import pytest

import nsr_regel184 as R
import nsr_tabellen as T
from nsr_zufall import VecSplitMix64


def _fahrzeugregel(links, mitte, rechts):
    """Definition der Regel: die Zelle ist danach besetzt, wenn ihr Fahrzeug stehen bleibt (besetzt, Zelle davor besetzt) oder eines hineinfährt (frei, links ein Fahrzeug)."""
    return 1 if (mitte == 1 and rechts == 1) or (mitte == 0 and links == 1) else 0


def _bewegung(zellen):
    """Zweiter Rechenweg: jedes Fahrzeug mit freier Zelle davor fährt eine Zelle, alle gleichzeitig (Listenschleife)."""
    n = len(zellen)
    fahrer = [i for i in range(n) if zellen[i] == 1 and zellen[(i + 1) % n] == 0]
    neu = list(zellen)
    for i in fahrer:
        neu[i] = 0
    for i in fahrer:
        neu[(i + 1) % n] = 1
    return tuple(neu), len(fahrer)


def test_wolfram_nummer_der_fahrzeugregel_ist_184():
    nummer = sum(_fahrzeugregel(l, c, r) << (4 * l + 2 * c + r) for l in (0, 1) for c in (0, 1) for r in (0, 1))
    assert nummer == 184
    assert R.WOLFRAM == 184


def test_tabelle_hat_die_acht_zeilen_der_quelle():
    """111 -> 1, 110 -> 0, 101 -> 1, 100 -> 1, 011 -> 1, 010 -> 0, 001 -> 0, 000 -> 0 (QUELLEN Abschnitt 3)."""
    erwartet = {(1, 1, 1): 1, (1, 1, 0): 0, (1, 0, 1): 1, (1, 0, 0): 1, (0, 1, 1): 1, (0, 1, 0): 0, (0, 0, 1): 0, (0, 0, 0): 0}
    assert R.TABELLE_184 == erwartet
    assert R.tabelle(184) == erwartet


@pytest.mark.parametrize("L", range(3, 13))
def test_tabellenschritt_gleicht_der_fahrzeugbewegung_auf_allen_zustaenden(L):
    alle = np.array([[(s >> i) & 1 for i in range(L)] for s in range(1 << L)])
    neu = R.schritt(alle)
    for s in range(1 << L):
        erwartet, fahrer = _bewegung(tuple(alle[s]))
        assert tuple(neu[s]) == erwartet
        assert int(R.fahrer(alle[s])) == fahrer
        assert neu[s].sum() == alle[s].sum()               # Fahrzeugzahl erhalten


def test_handbeispiel_block_anfahrwelle():
    """Block aus 6 Fahrzeugen auf dem Ring mit 20 Zellen: Fahrzeug j (vorn = 0) fährt im Schritt j zum ersten Mal; nach 8 Schritten ist Fahrzeug j genau 8 - j Zellen gefahren."""
    L, k = 20, 6
    z = R.start_block(L, k)
    feld, fahrer = R.simuliere(z, k + 2)
    ort = [k - 1 - j for j in range(k)]
    erste = {}
    for t in range(k + 2):
        besetzt = set(np.nonzero(feld[t])[0])
        for j in range(k):
            if (ort[j] + 1) % L not in besetzt and j not in erste:
                erste[j] = t
            if (ort[j] + 1) % L not in besetzt:
                ort[j] = (ort[j] + 1) % L
    assert erste == {j: j for j in range(k)}
    assert list(fahrer[: k + 2]) == [1, 2, 3, 4, 5, 6, 6, 6]
    assert sorted(np.nonzero(feld[k + 2])[0]) == sorted(((k - 1 - j) + (k + 2 - j)) % L for j in range(k))


def test_aufzaehlung_aller_zustaende_gleicht_der_formel_und_dem_zweiten_verfahren():
    """Alle 2^L Zustände, L = 4 bis 12: ab Schritt 2L fahren genau min(N, L-N); größte Einschwingzeit je N gleich min(N, L-N) - 1; das Ergebnis des bitweisen Verfahrens
    gleicht einer Schleife über die Zustände mit der Listenbewegung (L <= 9)."""
    for L in range(4, 13):
        a = R.aufzaehlung_einschwingzeit(L)
        assert a["ab_2L_exakt"], L
        for n in range(1, L):
            assert a["einschwing"][n] == min(n, L - n) - 1 == R.formel_einschwingzeit(n, L), (L, n)
    for L in (5, 6, 7, 8, 9):
        a = R.aufzaehlung_einschwingzeit(L)
        for n in range(1, L):
            schlecht = 0
            for plaetze in itertools.combinations(range(L), n):
                zellen = tuple(1 if i in plaetze else 0 for i in range(L))
                letzte = -1
                for t in range(3 * L):
                    zellen, m = _bewegung(zellen)
                    if m != min(n, L - n):
                        letzte = t
                schlecht = max(schlecht, letzte + 1)
            assert schlecht == a["einschwing"][n], (L, n)


def test_eingefrorene_aufzaehlung_gleicht_der_neuen_rechnung_bis_l_12():
    tab = T.lade("regel184")
    for L in range(4, 13):
        neu = R.aufzaehlung_einschwingzeit(L)
        assert tab[(L,)]["ab_2L_exakt"] is True
        assert {int(k): v for k, v in tab[(L,)]["einschwing"].items()} == neu["einschwing"]
    assert sorted(k[0] for k in tab) == list(range(4, 15))
    for L in range(4, 15):                                    # alle 88 Fälle (L, N) der Tabelle
        for n in range(1, L):
            assert tab[(L,)]["einschwing"][str(n)] == min(n, L - n) - 1
    assert sum(len(v["einschwing"]) for v in tab.values()) == 88


def test_einschwingzeit_ist_die_letzte_abweichung_plus_eins():
    assert R.einschwingzeit([1, 2, 3, 3, 3], 3, 10) == 2          # m = 3: letzte Abweichung an Position 1
    assert R.einschwingzeit([3, 3, 3], 3, 10) == 0
    f = np.array([[1, 3, 3], [3, 3, 3]])
    assert list(R.einschwingzeit(f, 3, 10)) == [1, 0]


def test_zufallsstart_hat_genau_n_fahrzeuge_und_verteilt_gleichmaessig():
    z = R.start_zufall(30, 7, VecSplitMix64(3), 4000)
    assert (z.sum(axis=1) == 7).all()
    anteil = z.mean(axis=0)
    assert np.abs(anteil - 7 / 30).max() < 0.03                    # jede Zelle etwa gleich oft besetzt
    assert R.start_zufall(30, 0, VecSplitMix64(3), 2).sum() == 0


def test_abwechselnd_und_block():
    assert list(R.start_abwechselnd(12, 4)) == [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]
    assert list(R.start_block(6, 3)) == [1, 1, 1, 0, 0, 0]


def test_randfaelle_leerer_und_voller_ring():
    leer = np.zeros(8, dtype=int)
    assert R.fahrer(leer) == 0 and (R.schritt(leer) == 0).all()
    voll = np.ones(8, dtype=int)
    assert R.fahrer(voll) == 0 and (R.schritt(voll) == 1).all()
    assert R.fluss_formel(0, 8) == 0 and R.fluss_formel(8, 8) == 0
    f = np.zeros(3, dtype=int)
    f[0] = 1                                                        # kleinster Ring L = 3 mit einem Fahrzeug: fährt jeden Schritt
    _, fahrer = R.simuliere(f, 5)
    assert list(fahrer) == [1] * 5
    z2 = np.array([1, 0])                                          # L = 2, N = 1
    assert list(R.schritt(z2)) == [0, 1]
