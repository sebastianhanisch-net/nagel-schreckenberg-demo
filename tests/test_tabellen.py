"""Eingefrorene Tabellen: Dateien vorhanden, Schlüssel gleich der Vorschrift, Werte plausibel, Stichprobe neu gerechnet, Erzeuger mit --check lauffähig."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

import nsr_tabellen as T

ROOT = Path(__file__).resolve().parent.parent


def _erzeuger():
    spec = importlib.util.spec_from_file_location("nsr_make_tables", ROOT / "tools" / "nsr_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", list(T.REIHENFOLGE))
def test_datei_hat_genau_die_schluessel_der_vorschrift(name):
    assert T.datei(name).exists()
    keys_fn = T.TABELLEN[name][0]
    keys = [tuple(k) for k in keys_fn()]
    assert len(set(keys)) == len(keys)                       # keine doppelten Schlüssel
    assert set(T.lade(name)) == set(keys)


@pytest.mark.parametrize("name", list(T.REIHENFOLGE))
def test_datei_hat_zeilenenden_lf_und_gueltiges_json_ohne_nan(name):
    roh = T.datei(name).read_bytes()
    assert b"\r" not in roh
    daten = json.loads(roh.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))   # NaN/Infinity würden hier fehlschlagen
    assert daten["tabelle"] == name


def test_stichprobe_jeder_tabelle_gleicht_der_neuen_rechnung():
    er = _erzeuger()
    for name in T.REIHENFOLGE:
        assert er.pruefe(name) == 0, name


def test_zahlenwerte_sind_endlich_und_in_ihren_bereichen():
    for name in ("fein", "fein005", "l400", "laenge"):
        for key, z in T.lade(name).items():
            assert 0 <= z["J"] <= 1 and z["J_se"] >= 0 and 0 <= z["f0"] <= 1 and z["q"] >= 0, (name, key)
            assert math.isfinite(z["J"] + z["J_se"] + z["f0"] + z["q"])
    for name in ("start", "p0"):
        for key, z in T.lade(name).items():
            for J, se, f0 in z["fenster"]:
                assert 0 <= J <= 1 and se >= 0 and 0 <= f0 <= 1, (name, key)
    for key, z in T.lade("vmax1").items():
        assert 0 <= z["J"] <= 0.5 and 0 <= z["formel"] <= 0.5


def test_nullspalten_sind_kein_fehler_der_messung():
    """Eine Spalte mit lauter Nullen wäre ein Bug-Signal (die Variante liefe nie): Stau-Anteil und Staulänge sind in jeder Messreihe bei hoher Dichte positiv."""
    t = T.lade("fein")
    for satz in "AB":
        for p in T.FEIN_PS[1:]:
            zeilen = T.fein_zeilen(satz, p)
            assert max(z["f0"] for z in zeilen) > 0.05 and max(z["q"] for z in zeilen) > 1
    assert any(z["f0"] > 0 for z in t.values())


def test_zeilen_sind_nach_dichte_sortiert_und_zwei_mengen_gleich_gross():
    for p in T.FEIN_PS:
        a, b = T.fein_zeilen("A", p), T.fein_zeilen("B", p)
        assert [z["N"] for z in a] == [z["N"] for z in b] == sorted(z["N"] for z in a)
    with pytest.raises(ValueError):
        T.fein_zeilen("A", 0.1, 777)


def test_laenge_und_start_zugriffe():
    assert [z["L"] for z in T.laenge_zeilen("A", 0.5, 0.10)] == list(T.LAENGE_LS)
    assert len(T.start_fenster("zufall", 1000, 0.1, 0.15)) == T.START_FENSTER
    assert len(T.p0_fenster("A", 0.5, "zufall")) == T.P0_FENSTER


def test_lage_maximum_gleicht_dem_maximum_der_zeilen():
    lage = T.lage_maximum_fein()
    for p in T.FEIN_PS:
        zeilen = T.fein_zeilen("A", p)
        assert lage[p] == max(zeilen, key=lambda z: z["J"])["rho"]
