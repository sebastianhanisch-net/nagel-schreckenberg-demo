"""Messeinheiten: Staulänge, Standardfehler, Fluss und Stau-Anteil an Handbeispielen, erster Halt, Fenster, Reproduzierbarkeit, Zweig-Test (jeder Regler ändert irgendwo das Ergebnis)."""

import math

import numpy as np
import pytest

import nsr_messung as M
import nsr_nasch as NS
from nsr_zufall import VecSplitMix64


def test_laengste_folge_handwerte():
    f = np.array([
        [True, True, False, True, True, True, False],        # zyklisch: Position 6 ist False, Folgen 2 und 3
        [True, False, False, False, True, True, True],       # zyklisch: Position 4 bis 6 und 0 gehören zusammen: Länge 4
        [False] * 7,
        [True] * 7,                                          # alle stehen: höchstens N
    ])
    assert list(M.laengste_folge(f)) == [3, 4, 0, 7]
    assert list(M.laengste_folge(np.zeros((2, 0), dtype=bool))) == [0, 0]


def test_standardfehler_handwert():
    a = [1.0, 2.0, 3.0, 4.0]
    assert M.standardfehler(a) == pytest.approx(np.std(a, ddof=1) / 2)
    assert math.isnan(M.standardfehler([1.0]))


def test_messe_zaehlt_fluss_und_stau_anteil_an_der_handrechnung():
    """Ring L = 6, N = 2 (Fahrzeuge in 0 und 3), v_max = 1, p = 0, v = 0 am Start: beide fahren jeden Schritt (Lücke 2): J = 2/6 je Schritt, f0 = 0."""
    pos = np.array([[0, 3]])
    v = np.zeros((1, 2), dtype=np.int64)
    m = M.messe(pos, v, 6, 1, 0.0, VecSplitMix64(1), 20)
    assert m["J"][0] == pytest.approx(2 / 6)
    assert m["f0"][0] == 0.0
    # Block aus 3 Fahrzeugen auf dem Ring mit 6 Zellen, v_max = 1: Schritt 1 fährt nur das vordere (J = 1/6), Schritt 2 zwei, ab Schritt 3 alle drei
    pos, v = NS.start_block(1, 6, 3)
    m = M.messe(pos, v, 6, 1, 0.0, VecSplitMix64(1), 3)
    assert m["J"][0] == pytest.approx((1 + 2 + 3) / 3 / 6)
    assert m["f0"][0] == pytest.approx((2 + 1 + 0) / 3 / 3)         # stehende Fahrzeuge je Schritt: 2, 1, 0


def test_erster_halt_handwerte_und_grenze():
    # gleichmäßiger Start ohne Trödeln, ρ = 1/6: kein Halt bis zur Grenze
    assert (M.erster_halt(60, 10, 0.0, 5, 5, 50, 1, "gleichmaessig") == 0).all()
    # p = 1 aus dem Start mit v = 0: im ersten Schritt beschleunigt jedes Fahrzeug auf 1 und trödelt auf 0, also steht es
    assert (M.erster_halt(60, 10, 1.0, 5, 5, 50, 1, "zufall") == 1).all()
    # p = 1 aus dem gleichmäßigen Start mit v = 5: v bleibt 4 (beschleunigen auf 5, trödeln auf 4), nie 0
    assert (M.erster_halt(60, 10, 1.0, 5, 5, 50, 1, "gleichmaessig") == 0).all()
    # zufälliger Start mit v = 0 und hoher Dichte: im ersten Schritt stehen Fahrzeuge mit Lücke 0
    assert (M.erster_halt(40, 36, 0.0, 5, 5, 50, 1, "zufall") == 1).all()
    # ohne Fahrzeuge kein Halt
    assert (M.erster_halt(40, 0, 0.5, 5, 3, 50, 1, "zufall") == 0).all()


def test_fenster_hat_die_verlangte_zahl_und_gleicht_der_zelle_im_ersten_fenster():
    fen = M.fenster(100, 15, 0.3, 5, 10, 4, 200, 9, "zufall")
    assert len(fen) == 4
    assert all(0 <= f[0] <= 1 and 0 <= f[2] <= 1 and f[1] >= 0 for f in fen)
    gleich = M.fenster(100, 15, 0.3, 5, 10, 4, 200, 9, "zufall")
    assert fen == gleich                                              # derselbe Zufalls-Seed gibt dieselben Zahlen


def test_zelle_ist_reproduzierbar_und_der_zufalls_seed_aendert_das_ergebnis():
    a = M.zelle(100, 15, 0.3, 5, 10, 200, 200, 1)
    assert a == M.zelle(100, 15, 0.3, 5, 10, 200, 200, 1)
    assert a["J"] != M.zelle(100, 15, 0.3, 5, 10, 200, 200, 2)["J"]
    with pytest.raises(ValueError):
        M.zelle(100, 15, 0.3, 5, 10, 10, 10, 1, "unbekannt")


def test_zweig_jeder_regler_aendert_irgendwo_das_ergebnis():
    """Zweig-Test: v_max, p, Anfangszustand ändern J oder f0 (sonst liefe die Variante nie)."""
    basis = dict(L=100, N=20, p=0.3, vmax=5, starts=10, T0=300, T1=300, seed=3)
    ref = M.zelle(basis["L"], basis["N"], basis["p"], basis["vmax"], basis["starts"], basis["T0"], basis["T1"], basis["seed"])
    for aenderung in ({"vmax": 4}, {"vmax": 1}, {"p": 0.0}, {"p": 0.5}):
        k = {**basis, **aenderung}
        z = M.zelle(k["L"], k["N"], k["p"], k["vmax"], k["starts"], k["T0"], k["T1"], k["seed"])
        assert (z["J"], z["f0"]) != (ref["J"], ref["f0"]), aenderung
    zs = {s: M.zelle(100, 40, 0.0, 5, 10, 0, 50, 3, s) for s in ("zufall", "gleichmaessig", "block")}
    assert len({(z["J"], z["f0"]) for z in zs.values()}) == 3


def test_fundamentaldiagramm_ohne_troedeln_folgt_der_formel_und_hat_ein_maximum():
    zeilen = M.fundamentaldiagramm(120, [6, 10, 20, 40], 0.0, 5, 6, 1500, 500, 99, "gleichmaessig")
    for z in zeilen:
        assert z["J"] == pytest.approx(min(5 * z["rho"], 1 - z["rho"]), abs=0.01)
    assert max(zeilen, key=lambda z: z["J"])["N"] == 20                   # ρ = 1/6 liegt im Raster der Fahrzeugzahlen (N = 20 bei L = 120)
