"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle (inklusive Grenze) und jede Zahl im Text, auch an den Reglerrändern."""

import pytest

import nsr_evaluation as ev


def _z(rho, J, se=0.001, f0=0.0, q=0.0):
    return {"rho": rho, "J": J, "J_se": se, "f0": f0, "q": q}


# --- Kennzahlen -------------------------------------------------------------------------------------------------------------------------------

def test_formel_p0_und_untergrenze():
    assert ev.fluss_formel_p0(0.1, 5) == pytest.approx(0.5)
    assert ev.fluss_formel_p0(0.5, 5) == pytest.approx(0.5)
    assert ev.fluss_formel_p0(1 / 6, 5) == pytest.approx(5 / 6)
    assert ev.stau_untergrenze(70, 100) == pytest.approx(40 / 70)
    assert ev.stau_untergrenze(50, 100) == 0.0                          # N = L/2: Grenze inklusive, keine Untergrenze
    assert ev.stau_untergrenze(10, 100) == 0.0 and ev.stau_untergrenze(0, 100) == 0.0


def test_rasterteilmenge_schliesst_ein_sechstel_aus():
    zeilen = [_z(0.04, 1), _z(0.05, 1), _z(0.06, 1), _z(0.10, 1), _z(1 / 6, 1), _z(0.17, 1), _z(0.30, 1)]
    assert [z["rho"] for z in ev.raster_teilmenge(zeilen, 0.05)] == [0.05, 0.10, 0.30]
    assert [z["rho"] for z in ev.raster_teilmenge(zeilen, 0.02)] == [0.04, 0.06, 0.10, 0.30]
    assert [z["rho"] for z in ev.raster_teilmenge(zeilen, 0.01)] == [0.04, 0.05, 0.06, 0.10, 0.17, 0.30]


def test_maximum_und_nicht_unterscheidbar():
    d = 2 * 0.01 * 2 ** 0.5                                              # 2 * hypot(se, se) bei se = 0,01
    zeilen = [_z(0.1, 0.30, 0.01), _z(0.2, 0.40, 0.01), _z(0.3, 0.40 - 0.999 * d, 0.01), _z(0.4, 0.40 - 1.001 * d, 0.01)]
    assert ev.maximum(zeilen)["rho"] == 0.2
    nu = ev.nicht_unterscheidbar(zeilen)
    assert 0.2 in nu and 0.3 in nu and 0.1 not in nu and 0.4 not in nu   # knapp innerhalb 2 Standardfehlern der Differenz: nicht unterscheidbar; knapp außerhalb: unterscheidbar
    assert ev.maximum([_z(0.1, 0.5), _z(0.2, 0.5)])["rho"] == 0.1       # Gleichstand: kleinere Dichte


def test_staudichte_schwelle_inklusive():
    zeilen = [_z(0.1, 1, f0=0.0), _z(0.2, 1, f0=0.05), _z(0.3, 1, f0=0.20)]
    assert ev.staudichte(zeilen, 0.05) == 0.2                           # f0 genau gleich der Schwelle zählt
    assert ev.staudichte(zeilen, 0.10) == 0.3
    assert ev.staudichte(zeilen, 0.5) is None


def test_z_wert_und_einschwingband():
    assert ev.z_wert(1.0, 0.3, 0.0, 0.4) == pytest.approx(2.0)
    assert ev.z_wert(1.0, 0.0, 1.0, 0.0) == 0.0
    fenster = [(0.5, 0.001, 0), (0.46, 0.001, 0), (0.30, 0.001, 0), (0.30, 0.001, 0), (0.30, 0.001, 0), (0.3015, 0.001, 0)]
    assert ev.erstes_fenster_im_band(fenster) == 2
    fenster2 = [(0.5, 0.001, 0), (0.30, 0.001, 0), (0.30, 0.001, 0), (0.30, 0.001, 0), (0.30, 0.001, 0)]
    assert ev.erstes_fenster_im_band(fenster2) == 1
    assert ev.erstes_fenster_im_band([(0.30, 0.0, 0)] * 5) == 0
    assert ev.erstes_fenster_im_band([(0.3, 0.0, 0), (0.3, 0.0, 0), (0.3, 0.0, 0), (0.3, 0.0, 0), (0.3, 0.0, 0), (0.3 + 0.0049, 0.0, 0)]) == 0   # innerhalb 0,005 absolut


# --- Verdikte ---------------------------------------------------------------------------------------------------------------------------------

def test_verdict_ring_p0_stimmt_mit_formel_und_warnt_bei_abstand():
    kind, text = ev.verdict_ring(100, 10, 5, 0.0, "gleichmäßig", 0.5, 0.5, 0.0, 0.0, 0.0, 20, 500, 0)
    assert kind == "success" and "0,5000" in text and "Abstand 0,0000" in text and "ρ = 0,100" in text
    kind, text = ev.verdict_ring(100, 10, 5, 0.0, "Block", 0.2, 0.2, 0.0, 0.5, 4.0, 20, 500, 100)
    assert kind == "warning" and "nach 100 Einschwingschritten noch nicht stationär" in text
    kind, text = ev.verdict_ring(100, 15, 5, 0.3, "gleichmäßig", 0.4, 0.45, 0.001, 0.1, 2.0, 20, 500, 0)
    assert kind == "info" and "keine geschlossene Formel" in text and "Fluss J = 0,4500 ± 0,0010" in text


def test_verdict_ring_grenze_des_abstands_ist_inklusive():
    assert ev.verdict_ring(100, 10, 5, 0.0, "x", 0.5, 0.5099, 0.0, 0.0, 0.0, 20, 500, 0)[0] == "success"      # Abstand knapp unter 0,01
    assert ev.verdict_ring(100, 10, 5, 0.0, "x", 0.5, 0.5101, 0.0, 0.0, 0.0, 20, 500, 0)[0] == "warning"


def test_verdict_regel184_aufzaehlung_und_zufallsstart():
    kind, text = ev.verdict_regel184(12, 5, 3, 5, 4, 4, "aufzaehlung", 4096)
    assert kind == "success" and "Ab Schritt 3 fahren genau 5 von 5 Fahrzeugen" in text and "aller 2^12 = 4096 Zustände" in text and "Formel min(N, L − N) − 1 = 4" in text
    assert ev.verdict_regel184(12, 5, 3, 5, 3, 4, "aufzaehlung", 4096)[0] == "warning"
    kind, text = ev.verdict_regel184(40, 10, 5, 10, 8, 9, "zufall", 200)
    assert kind == "success" and "über 200 Zufallsstarts" in text
    kind, text = ev.verdict_regel184(40, 10, 5, 10, 10, 9, "zufall", 200)
    assert kind == "warning" and "gilt nicht" in text


def test_verdict_regel184_ohne_bewegung_an_den_raendern():
    for N in (0, 12):
        kind, text = ev.verdict_regel184(12, N, 0, 0, 0, -1, "aufzaehlung", 4096)
        assert kind == "info" and "kein Fahrzeug kann fahren" in text


def test_verdict_fundamental_nennt_maximum_lage_und_raster_005():
    z = [_z(0.10, 0.60), _z(0.12, 0.66), _z(0.14, 0.64), _z(0.15, 0.62)]
    z05 = [_z(0.10, 0.60), _z(0.15, 0.62)]
    kind, text = ev.verdict_fundamental(1200, 0.3, 5, 0.01, z, z05)
    assert kind == "info" and "Maximum J = 0,6600 bei ρ = 0,120 (Lage ± 0,005)" in text and "auf dem Raster 0,05 J = 0,6200 bei ρ = 0,15" in text
    kind, text = ev.verdict_fundamental(400, 0.0, 5, 0.05, z05, z05, (0.16, 0.5), [0.12, 0.13])
    assert "Formel ohne Zufallsbremsung: Maximum 0,8333 bei ρ = 1/6" in text and "0,120 bis 0,130" in text and "Eingefroren bei L = 1200" in text and "+24,0 %" in text


def test_verdict_stau_p0_gleichmaessig_halb_und_darueber():
    kind, text = ev.verdict_stau("gleichmaessig", 600, 300, 0.0, 40, 5000, 0, None, 0.0, 0.0, 0.0, 2000, 1000)      # ρ = 0,5: Grenze inklusive
    assert kind == "success" and "kein Fahrzeug hält an" in text
    assert ev.verdict_stau("gleichmaessig", 600, 300, 0.0, 40, 5000, 0, None, 0.01, 0.02, 0.0, 2000, 1000)[0] == "warning"
    kind, text = ev.verdict_stau("gleichmaessig", 600, 420, 0.0, 40, 5000, 40, 1.0, 2 / 7, 2 / 7, 0.0, 2000, 1000)    # ρ = 0,7: (2N − L)/N = 240/420
    assert kind == "warning" and "mindestens (2N − L)/N = 0,571" in text                                              # f0 = 0,286 liegt unter der Untergrenze
    kind, text = ev.verdict_stau("gleichmaessig", 600, 420, 0.0, 40, 5000, 40, 1.0, 240 / 420, 240 / 420, 0.0, 2000, 1000)
    assert kind == "success" and "0,571" in text


def test_verdict_stau_p0_zufall_und_p_positiv():
    kind, text = ev.verdict_stau("zufall", 600, 180, 0.0, 40, 5000, 40, 1.0, 0.088, 0.1, 3.0, 2000, 1000)
    assert kind == "info" and "Anfangsstau bleibt" in text and "0,088" in text
    kind, text = ev.verdict_stau("zufall", 600, 60, 0.0, 40, 5000, 40, 1.0, 0.0, 0.0, 0.0, 2000, 1000)
    assert "kein Anfangsstau" in text
    kind, text = ev.verdict_stau("gleichmaessig", 600, 60, 0.1, 40, 5000, 25, 3247.0, 0.05, 0.1, 2.0, 2000, 1000)
    assert "in 25 von 40 Starts" in text and "Median der Zeit bis zum ersten Halt 3247 Schritte" in text and "nicht angehalten bis zur Grenze" in text and "nicht „hält nie an“" in text
    kind, text = ev.verdict_stau("gleichmaessig", 600, 60, 0.1, 40, 5000, 40, 12.0, 0.05, 0.1, 2.0, 2000, 1000)
    assert "in allen 40 Starts" in text and "nicht angehalten" not in text
    kind, text = ev.verdict_stau("gleichmaessig", 600, 60, 0.1, 40, 5000, 0, None, 0.0, 0.0, 0.0, 2000, 1000)
    assert "in 0 von 40 Starts" in text and "Median" not in text


def test_verdict_laenge_schwelle_zwei_prozent_inklusive():
    kind, text = ev.verdict_laenge(100, 0.5, 0.10, 0.4146, 0.3169, 0.2, 9.9)
    assert kind == "warning" and "+30,8 %" in text and "innerhalb 2 %: nein" in text and "von 0,2 auf 9,9" in text and "Maximum über mehr Staus" in text
    kind, text = ev.verdict_laenge(800, 0.5, 0.10, 1.0199, 1.0, 6.3, 9.9)
    assert kind == "success" and "+2,0 %" in text and "innerhalb 2 %: ja" in text
    assert ev.verdict_laenge(800, 0.5, 0.10, 0.9801, 1.0, 6.3, 9.9)[0] == "success"
    assert ev.verdict_laenge(800, 0.5, 0.10, 1.0201, 1.0, 6.3, 9.9)[0] == "warning"


def test_verdict_einschwing_kein_unterschied_grenze_drei_se():
    kind, text = ev.verdict_einschwing(1000, 0.3, 0.1, "zufälliger Start", "gleichmäßiger Start", 0.3000, 0.0010, 0.3030, 0.0010, 0, 1, 1000)
    assert "kein Unterschied" in text and kind == "info" and "z = -2,1" in text
    assert "Erstes Fenster im Band (zufälliger Start / gleichmäßiger Start): Fenster 1 / Fenster 2" in text
    kind, text = ev.verdict_einschwing(1000, 0.3, 0.1, "a", "b", 0.30, 0.001, 0.30 + 2.99 * (2 ** 0.5) * 0.001, 0.001, 0, None, 1000)
    assert "kein Unterschied" in text and "kein Fenster im Band" in text                  # z = -2,99: knapp unter der Grenze
    kind, text = ev.verdict_einschwing(1000, 0.3, 0.1, "a", "b", 0.30, 0.001, 0.30 + 3.01 * (2 ** 0.5) * 0.001, 0.001, 0, None, 1000)
    assert kind == "warning" and "kein Unterschied" not in text                           # z = -3,01: darüber
    kind, text = ev.verdict_einschwing(1000, 0.3, 0.1, "a", "b", 0.30, 0.001, 0.40, 0.001, 0, 0, 1000)
    assert kind == "warning" and "Unterschied (Grenze" in text and "kein Unterschied" not in text
    kind, text = ev.verdict_einschwing(1000, 0.0, 0.3, "a", "b", 0.5, 0.0, 0.5, 0.0, 0, 0, 2000, (0.088, 0.0))
    assert "Stau-Anteil bei p = 0 im letzten Fenster: 0,088 (a) gegen 0,000 (b)" in text


def test_verdict_exakt_richtung_und_zahlen():
    kind, text = ev.verdict_exakt(8, 4, 0.5, 0.16406, 0.14645, 0.1641, 0.0005, 70)
    assert kind == "info" and "exakt J = 0,16406 (70 Zustände)" in text and "über der Formel" in text and "Abstand 0,01761" in text and "Endlichkeitseffekt" in text
    _, text = ev.verdict_exakt(8, 4, 0.5, 0.14, 0.14645, 0.14, 0.0005, 70)
    assert "unter der Formel" in text
