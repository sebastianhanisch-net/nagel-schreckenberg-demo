"""Jede Zahl der README und der App-Texte, nachgerechnet aus den eingefrorenen Messtabellen (`data/nsr_*.json`) und den Auswertungsfunktionen der App.

Die Tabellen der README entstehen aus `tabellen_markdown()`; der Test vergleicht jede Zeile mit der README und prüft die Aussagen darunter an Bändern
(keine Laufzeitschwellen; Zufallszahlen sind SplitMix64, bitgleich auf jeder Plattform, Mittelwerte weichen höchstens in der letzten Stelle ab).
Zähleinheiten: Fluss J = Fahrzeuge je Zelle und Schritt; Stau-Anteil f0 = Anteil der Fahrzeuge mit v = 0 (Zeitmittel); Staulänge q = längste Folge stehender Fahrzeuge.
Gegenprobe jeder Absolutaussage steht in `test_regel184.py`, `test_nasch.py` und `test_oracle_nagel_schreckenberg.py`."""

import math
from pathlib import Path

import pytest

import nsr_evaluation as EV
import nsr_exakt as EX
import nsr_tabellen as T

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""


def de(x, n=4):
    return f"{x:.{n}f}".replace(".", ",")


def proz(x):
    return f"{x:+.1f}".replace(".", ",") + " %"


# --- B3: Fundamentaldiagramm --------------------------------------------------------------------------------------------------------------------

def _lage_bereich(p):
    t = T.lade("fein005")
    zeilen = sorted((t[k] for k in t if k[0] == p), key=lambda z: z["rho"])
    nu = EV.nicht_unterscheidbar(zeilen)
    lo, hi = min(nu), max(nu)
    return de(lo, 3) if lo == hi else f"{de(lo, 3)} bis {de(hi, 3)}"


def zeilen_b3():
    reihen = []
    m0 = EV.maximum(T.fein_zeilen("A", 0.0))
    mb0 = EV.maximum(T.fein_zeilen("B", 0.0))
    reihen.append(f"| 0 | {de(m0['J'])} / {de(mb0['J'])} | {de(m0['rho'])} (1/6) | exakt 1/6 | – |")
    for p in T.FEIN_PS[1:]:
        ma = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p), 0.01))
        mb = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("B", p), 0.01))
        assert ma["rho"] == mb["rho"], p                                       # Lage in beiden Zufalls-Seed-Mengen gleich
        m4 = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p, 400), 0.01))
        reihen.append(f"| {de(p, 2)} | {de(ma['J'])} / {de(mb['J'])} | {de(ma['rho'], 2)} | {_lage_bereich(p)} | {de(m4['J'])} ({proz(100 * (m4['J'] / ma['J'] - 1))}) |")
    return reihen


# --- B4: Ringlänge -------------------------------------------------------------------------------------------------------------------------------

def abstand_laenge(satz, p, rho, L):
    zz = T.laenge_zeilen(satz, p, rho)
    return 100 * (next(z for z in zz if z["L"] == L)["J"] / zz[-1]["J"] - 1)


def zeilen_b4():
    reihen = []
    for (p, rho) in T.LAENGE_ZELLEN:
        teile = " | ".join(f"{proz(abstand_laenge('A', p, rho, L))} / {proz(abstand_laenge('B', p, rho, L))}" for L in (100, 200, 400, 800))
        reihen.append(f"| {de(p, 1)} | {de(rho, 2)} | {teile} |")
    return reihen


def zeilen_b4_q():
    zz = T.laenge_zeilen("A", 0.5, 0.10)
    return [f"| q (Menge A) | " + " | ".join(de(z["q"], 1) for z in zz[3:]) + " |",
            f"| f0 (Menge A) | " + " | ".join(de(z["f0"], 3) for z in zz[3:]) + " |"]


# --- B5: Einschwingen und Anfangszustand --------------------------------------------------------------------------------------------------------

def zeilen_b5():
    reihen = []
    for (L, p, rho) in T.START_ZELLEN:
        fz, fg = T.start_fenster("zufall", L, p, rho), T.start_fenster("gleichmaessig", L, p, rho)
        z = EV.z_wert(fz[-1][0], fz[-1][1], fg[-1][0], fg[-1][1])
        ea, eb = EV.erstes_fenster_im_band(fz), EV.erstes_fenster_im_band(fg)
        reihen.append(f"| {L} | {de(p, 1)} | {de(rho, 2)} | {de(fz[-1][0])} / {de(fg[-1][0])} | {z:+.2f} | {ea + 1} / {eb + 1} |".replace(".", ","))
    return reihen


# --- B6: Staudichte je Kriterium ----------------------------------------------------------------------------------------------------------------

def zeilen_b6():
    reihen = []
    for p in T.FEIN_PS:
        za = EV.raster_teilmenge(T.fein_zeilen("A", p), 0.01)
        zb = EV.raster_teilmenge(T.fein_zeilen("B", p), 0.01)
        a = [EV.staudichte(za, s) for s in (0.02, 0.05, 0.10)]
        b = [EV.staudichte(zb, s) for s in (0.02, 0.05, 0.10)]
        assert a == b, (p, a, b)                                                    # beide Zufalls-Seed-Mengen geben dieselbe Staudichte

        def f(x):
            return "nie bis 0,30" if x is None else de(x, 2)
        reihen.append(f"| {de(p, 2)} | {f(a[0])} | {f(a[1])} | {f(a[2])} |")
    return reihen


# --- B7: p = 0, Anfangszustand und Stau-Anteil ---------------------------------------------------------------------------------------------------

def zeilen_b7():
    reihen = []
    for r in T.P0_RHOS:
        N = int(round(r * T.P0_L))
        g = lambda satz, kind: T.p0_fenster(satz, r, kind)[-1][2]   # noqa: E731
        reihen.append(f"| {de(r, 2)} | {de(g('A', 'zufall'), 3)} / {de(g('B', 'zufall'), 3)} | {de(g('A', 'gleichmaessig'), 3)} / {de(g('B', 'gleichmaessig'), 3)} | {de(EV.stau_untergrenze(N, T.P0_L), 3)} |")
    return reihen


# --- B8, exakt ------------------------------------------------------------------------------------------------------------------------------------

def abstand_vmax1(L):
    t = T.lade("vmax1")
    return max(abs(t[(L, p, k)]["J"] - t[(L, p, k)]["formel"]) for p in T.VMAX1_PS for k in range(1, 10))


def zeilen_exakt():
    t = T.lade("exakt")
    return [f"| {L} | {t[(L,)]['zustaende']} | {de(t[(L,)]['J'], 5)} |" for L in T.EXAKT_LS]


def tabellen_markdown():
    return {"b3": zeilen_b3(), "b4": zeilen_b4(), "b4q": zeilen_b4_q(), "b5": zeilen_b5(), "b6": zeilen_b6(), "b7": zeilen_b7(), "exakt": zeilen_exakt()}


@pytest.fixture(scope="module")
def readme():
    assert README, "README.md fehlt"
    return README


@pytest.mark.parametrize("name", ["b3", "b4", "b4q", "b5", "b6", "b7", "exakt"])
def test_tabellenzeilen_der_readme_gleichen_den_messtabellen(readme, name):
    for zeile in tabellen_markdown()[name]:
        assert zeile in readme, zeile


# --- B1: Regel 184 ------------------------------------------------------------------------------------------------------------------------------

def test_regel184_88_faelle_gleich_min_n_l_minus_n_minus_1(readme):
    t = T.lade("regel184")
    assert sorted(k[0] for k in t) == list(range(4, 15))
    faelle = [(L, int(n), w) for (L,), v in t.items() for n, w in v["einschwing"].items()]
    assert len(faelle) == 88 and "88 Fälle" in readme
    assert all(w == min(n, L - n) - 1 for L, n, w in faelle)
    assert all(v["ab_2L_exakt"] for v in t.values())


# --- B2/B3: Maximum, Raster, freier Ast ------------------------------------------------------------------------------------------------------

def test_fuenf_sechstel_bei_ein_sechstel_und_rastereffekt(readme):
    ma, mb = EV.maximum(T.fein_zeilen("A", 0.0)), EV.maximum(T.fein_zeilen("B", 0.0))
    assert ma["rho"] == pytest.approx(1 / 6) and ma["J"] == pytest.approx(5 / 6) and mb["J"] == pytest.approx(5 / 6)
    r05 = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", 0.0), 0.05))
    assert r05["rho"] == pytest.approx(0.20) and r05["J"] == pytest.approx(0.8)
    assert "0,8333" in readme and "0,8" in readme


def test_maximum_wandert_von_016_auf_008_und_sinkt_von_0739_auf_0326(readme):
    lagen = {p: EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p), 0.01)) for p in T.FEIN_PS[1:]}
    assert [lagen[p]["rho"] for p in T.FEIN_PS[1:]] == pytest.approx([0.16, 0.15, 0.13, 0.11, 0.09, 0.08])
    js = [lagen[p]["J"] for p in T.FEIN_PS[1:]]
    assert js == sorted(js, reverse=True) and 0.739 <= js[0] < 0.740 and 0.325 <= js[-1] < 0.327
    assert "0,16" in readme and "0,08" in readme and "0,739" in readme and "0,326" in readme


def test_lage_auf_dem_raster_005_liegt_innerhalb_halber_rasterbreite_der_lage_auf_dem_raster_001():
    for p in T.FEIN005_PS:
        t = T.lade("fein005")
        zeilen = sorted((t[k] for k in t if k[0] == p), key=lambda z: z["rho"])
        m = EV.maximum(zeilen)
        lage01 = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p), 0.01))["rho"]
        assert abs(m["rho"] - lage01) <= 0.005 + 1e-9, p
        assert all(abs(r - lage01) <= 0.011 for r in EV.nicht_unterscheidbar(zeilen)), p


def test_l400_liegt_ein_bis_sieben_prozent_ueber_l1200(readme):
    xs = []
    for p in T.FEIN_PS[1:]:
        m12 = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p), 0.01))["J"]
        m4 = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p, 400), 0.01))["J"]
        xs.append(100 * (m4 / m12 - 1))
    assert 1.0 <= min(xs) < 1.5 and 7.0 <= max(xs) < 7.6 and xs[0] == min(xs) and xs[-1] == max(xs)
    assert "1 bis 7 %" in readme


def test_freier_ast_j_durch_rho_gleich_vmax_minus_p(readme):
    for p in T.FEIN_PS:
        z = next(z for z in T.fein_zeilen("A", p) if abs(z["rho"] - 0.04) < 1e-9)
        assert z["J"] / z["rho"] == pytest.approx(5 - p, abs=0.02)
    z1 = next(z for z in T.fein_zeilen("A", 0.1) if abs(z["rho"] - 0.04) < 1e-9)
    z5 = next(z for z in T.fein_zeilen("A", 0.5) if abs(z["rho"] - 0.04) < 1e-9)
    assert de(z1["J"] / z1["rho"], 3) in readme and de(z5["J"] / z5["rho"], 3) in readme


# --- B4: Ringlänge ----------------------------------------------------------------------------------------------------------------------------------

def test_l100_ueber_wert_bei_l3200_und_l800_innerhalb_zwei_prozent(readme):
    assert 30 < abstand_laenge("A", 0.5, 0.10, 100) < 32 and 30 < abstand_laenge("B", 0.5, 0.10, 100) < 32
    for satz in "AB":
        for (p, rho) in T.LAENGE_ZELLEN:
            assert abs(abstand_laenge(satz, p, rho, 800)) < 1.6, (satz, p, rho)
            assert abs(abstand_laenge(satz, p, rho, 800)) < EV.SCHWELLE_LAENGE
    assert max(abs(abstand_laenge(s, p, r, 800)) for s in "AB" for (p, r) in T.LAENGE_ZELLEN) > 1.1       # die Vormessung (1,1 %) galt nicht mehr
    assert 5.5 < max(abs(abstand_laenge(s, p, r, 400)) for s in "AB" for (p, r) in T.LAENGE_ZELLEN) < 6.5
    assert "1,5 %" in readme and "6,2 %" in readme


def test_stau_anteil_saettigt_und_laengste_staulaenge_waechst_weiter(readme):
    for satz in "AB":
        for (p, rho) in T.LAENGE_ZELLEN:
            zz = T.laenge_zeilen(satz, p, rho)
            q = [z["q"] for z in zz if z["L"] >= 400]
            assert all(b > a for a, b in zip(q, q[1:])), (satz, p, rho, q)                 # q wächst bei jeder Verdopplung von 400 bis 3200
            assert abs(zz[-1]["f0"] - zz[4]["f0"]) <= 0.015                                # f0 ändert sich zwischen 800 und 3200 um höchstens 0,015
    q5 = [z["q"] for z in T.laenge_zeilen("A", 0.5, 0.10)][3:]
    zuwachs = [b - a for a, b in zip(q5, q5[1:])]
    assert all(1.8 <= x <= 2.2 for x in zuwachs)
    q5b = [z["q"] for z in T.laenge_zeilen("B", 0.5, 0.10)][3:]
    assert 1.4 <= min(b - a for a, b in zip(q5b, q5b[1:])) < 1.6
    assert "0,015" in readme


def test_stichprobengroessen_der_laengentabelle(readme):
    assert [T.laenge_starts(L) for L in T.LAENGE_LS] == [100, 100, 100, 100, 100, 40, 24]
    assert "24 Starts" in readme


# --- B5 --------------------------------------------------------------------------------------------------------------------------------------------

def test_anfangszustand_ohne_einfluss_auf_den_fluss_in_neun_von_neun_zellen(readme):
    zs = []
    for (L, p, rho) in T.START_ZELLEN:
        fz, fg = T.start_fenster("zufall", L, p, rho), T.start_fenster("gleichmaessig", L, p, rho)
        zs.append(EV.z_wert(fz[-1][0], fz[-1][1], fg[-1][0], fg[-1][1]))
        assert EV.erstes_fenster_im_band(fz) in (0, 1) and EV.erstes_fenster_im_band(fg) in (0, 1)
    assert len(zs) == 9 and max(abs(z) for z in zs) <= EV.SCHWELLE_Z
    assert 1.5 < max(abs(z) for z in zs) < 1.7 and "9 von 9" in readme


# --- B6 --------------------------------------------------------------------------------------------------------------------------------------------

def test_staudichte_haengt_am_kriterium(readme):
    for p in T.FEIN_PS[1:]:
        z = EV.raster_teilmenge(T.fein_zeilen("A", p), 0.01)
        d = [EV.staudichte(z, s) for s in (0.02, 0.05, 0.10)]
        assert d == sorted(d)
        assert (0.17, 0.18, 0.21) == tuple(EV.staudichte(EV.raster_teilmenge(T.fein_zeilen("A", 0.05), 0.01), s) for s in (0.02, 0.05, 0.10))
    assert EV.staudichte(EV.raster_teilmenge(T.fein_zeilen("A", 0.0), 0.01), 0.10) is None


# --- B7 --------------------------------------------------------------------------------------------------------------------------------------------

def test_p0_gleichmaessiger_start_untere_schranke_und_zufaelliger_start_darueber(readme):
    for r in T.P0_RHOS:
        N = int(round(r * T.P0_L))
        for satz in "AB":
            fg = T.p0_fenster(satz, r, "gleichmaessig")
            fz = T.p0_fenster(satz, r, "zufall")
            assert all(abs(f[2] - fg[-1][2]) < 1e-12 for f in fg)                       # in allen Fenstern gleich
            if r <= 0.5:
                assert fg[-1][2] == 0
            else:
                assert fg[-1][2] == pytest.approx(EV.stau_untergrenze(N, T.P0_L), abs=1e-3)
                assert fz[-1][2] >= fg[-1][2] - 1e-9
            for kind_fen in (fg, fz):
                assert kind_fen[-1][0] == pytest.approx(min(5 * r, 1 - r), abs=1e-9)    # J gleich der Formel in beiden Anfangszuständen
    zufaellig_01 = max(T.p0_fenster(s, 0.1, "zufall")[-1][2] for s in "AB")
    assert zufaellig_01 == 0
    assert all(T.p0_fenster(s, r, "zufall")[-1][2] > 0.005 for s in "AB" for r in (0.2, 0.3, 0.4, 0.45, 0.5))


# --- B8, exakter Ring ----------------------------------------------------------------------------------------------------------------------------

def test_vmax1_simulation_naeher_an_formel_bei_groesserem_ring(readme):
    assert abstand_vmax1(1000) < 0.00025 and 0.0006 < abstand_vmax1(200) < 0.0014
    assert de(abstand_vmax1(1000), 4) in readme and de(abstand_vmax1(200), 4) in readme


def test_exakte_werte_und_endlichkeitseffekt(readme):
    t = T.lade("exakt")
    soll = {8: 0.16406, 10: 0.16018, 12: 0.15770, 14: 0.15598, 16: 0.15472}
    for L, w in soll.items():
        assert t[(L,)]["J"] == pytest.approx(w, abs=6e-6) and t[(L,)]["rest"] < 1e-12
    assert t[(8,)]["formel"] == pytest.approx((1 - math.sqrt(0.5)) / 2) == pytest.approx(0.14645, abs=1e-5)
    js = [t[(L,)]["J"] for L in T.EXAKT_LS]
    assert js == sorted(js, reverse=True) and all(j > t[(8,)]["formel"] for j in js)
    assert [t[(L,)]["zustaende"] for L in T.EXAKT_LS] == [70, 252, 924, 3432, 12870]


def test_exakte_kette_live_gleicht_der_tabelle_fuer_l_bis_12():
    t = T.lade("exakt")
    for L in (8, 10, 12):
        assert EX.exakter_fluss(L, L // 2, 0.5)["J"] == pytest.approx(t[(L,)]["J"], rel=1e-9)


def test_readme_nennt_keine_nicht_gemessenen_zahlen_der_vormessung():
    """Zahlen der Vormessung (PCG64), die sich bei der Neumessung geändert haben, dürfen nur im Abschnitt über Befunde und Korrekturen stehen."""
    kopf, _, rest = README.partition("## Befunde und Korrekturen")
    abschnitt, _, _ = rest.partition("\n## ")
    for alt in ("innerhalb 1,1 %", "höchstens 1,4 Standardfehler"):
        assert alt not in kopf and alt not in README.replace(abschnitt, "")
