"""Experimente: Formen, Randfälle und Zuordnung der Rechenvorschriften (die Zahlen selbst stehen in test_claims.py)."""

import numpy as np
import pytest

import nsr_constants as C
import nsr_experimente as XP
import nsr_tabellen as T


def test_ring_analyse_form_und_wiederholbarkeit():
    a = XP.ring_analyse(60, 10, 5, 0.3, "zufall", 100, 7)
    b = XP.ring_analyse(60, 10, 5, 0.3, "zufall", 100, 7)
    c = XP.ring_analyse(60, 10, 5, 0.3, "zufall", 100, 8)
    assert a["feld"].shape == (C.T_BILD + 1, 60)
    assert (a["feld"] == b["feld"]).all() and a["J"] == b["J"]
    assert (a["feld"] != c["feld"]).any()
    assert ((a["feld"] >= 0).sum(axis=1) == 10).all()               # in jeder Zeile genau N Fahrzeuge
    assert a["feld"].max() <= 5 and a["feld"].min() >= -1


@pytest.mark.parametrize("start", C.STARTS)
@pytest.mark.parametrize("L,N", [(C.L_MIN, 1), (C.L_MIN, C.L_MIN - 1), (C.L_MAX, C.L_MAX - 1), (C.L_MAX, 1)])
def test_ring_analyse_randfaelle_endlich(start, L, N):
    a = XP.ring_analyse(L, N, 5, 0.5, start, 0, 1)
    assert all(np.isfinite(a[k]) for k in ("J", "J_se", "f0", "q", "J_bild", "f0_bild"))
    assert 0 <= a["J"] <= 1 and 0 <= a["f0"] <= 1


def test_ring_analyse_seed_ohne_wirkung_bei_p0_und_gleichmaessigem_start():
    a = XP.ring_analyse(100, 10, 5, 0.0, "gleichmaessig", 0, 1)
    b = XP.ring_analyse(100, 10, 5, 0.0, "gleichmaessig", 0, 999)
    assert (a["feld"] == b["feld"]).all()


def test_e1_aufzaehlung_und_zufallsquelle():
    e = XP.e1_lauf(12, 5, "block", 35)
    assert e["quelle"] == "aufzaehlung" and e["starts"] == 2 ** 12 and e["groesst"] == e["formel"] == 4
    z = XP.e1_lauf(40, 15, "zufall", 35)
    assert z["quelle"] == "zufall" and z["starts"] == C.E1_STARTS and z["groesst"] <= z["formel"]
    assert z["m"] == 15 and z["t_ein"] <= z["formel"]
    for form in C.E1_FORMEN:
        for L, N in ((12, 1), (12, 11), (200, 100)):
            r = XP.e1_lauf(L, N, form, 3)
            assert r["feld"].shape[1] == L and r["m"] == min(N, L - N)
            if form == "block":
                assert r["t_ein"] <= r["formel"]


def test_e2_dichten_und_live_erlaubnis():
    assert XP.e2_dichten(400, 0.01)[0] == 16 and XP.e2_dichten(400, 0.01)[-1] == 120 and len(XP.e2_dichten(400, 0.01)) == 27
    assert XP.e2_dichten(1200, 0.05) == [60, 120, 180, 240, 300, 360]
    assert XP.e2_live_erlaubt(400, 0.01) and not XP.e2_live_erlaubt(1200, 0.01) and XP.e2_live_erlaubt(1200, 0.02)


def test_e2_eingefroren_nur_fuer_vorhandene_zellen():
    assert XP.e2_eingefroren(0.3, 5, 1200) is not None and XP.e2_eingefroren(0.3, 5, 400) is not None
    assert XP.e2_eingefroren(0.0, 5, 400) is None            # bei L = 400 gibt es p = 0 nicht
    assert XP.e2_eingefroren(0.3, 3, 1200) is None and XP.e2_eingefroren(0.25, 5, 1200) is None


def test_e2_live_zeilen_sortiert_und_gueltig():
    z = XP.e2_live(400, 0.3, 5, 0.05)
    assert [r["rho"] for r in z] == sorted(r["rho"] for r in z) and len(z) == 6
    assert all(0 <= r["J"] <= 1 for r in z)


def test_e3_lauf_kennzahlen():
    gleich = XP.e3_lauf("gleichmaessig", 0.0, 180)
    assert gleich["angehalten"] == 0 and gleich["f0"] == 0 and gleich["median_halt"] is None
    dicht = XP.e3_lauf("gleichmaessig", 0.0, 420)                            # rho = 0,7: mindestens (2N - L)/N stehen
    assert dicht["angehalten"] == C.E3_STARTS and dicht["f0"] >= (2 * 420 - C.E3_L) / 420 - 1e-9


def test_e4_live_gleicht_nicht_der_eingefrorenen_zufalls_seed_menge_aber_liegt_nah():
    z = XP.e4_live(200, 0.5, 0.10)
    f = T.laenge_zeilen("A", 0.5, 0.10)[2]
    assert z["J"] != f["J"] and abs(z["J"] / f["J"] - 1) < 0.1


def test_e5_live_form():
    r = XP.e5_live(100, 0.1, 0.15)
    for kind in T.START_KINDER:
        assert len(r[kind]) == C.E5_LIVE_FENSTER and all(len(f) == 3 for f in r[kind])


def test_e6_lauf_randfaelle():
    r = XP.e6_lauf(6, 1, 0.5)
    assert r["zustaende"] == 6 and 0 < r["J"] < 1 and abs(r["J"] - r["J_sim"]) < 0.02
    r = XP.e6_lauf(C.E6_L_MAX, C.E6_L_MAX - 1, 0.95)
    assert np.isfinite(r["J"]) and r["rest"] < 1e-9
