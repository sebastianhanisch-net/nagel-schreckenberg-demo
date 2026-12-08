"""Presets: jedes hat Hilfetext und alle Schlüssel, liegt in den Reglergrenzen, das erste gleicht den Standardwerten, und jedes zeigt, was sein Name sagt."""

import numpy as np
import pytest

import nsr_constants as C
import nsr_evaluation as EV
import nsr_experimente as XP
import nsr_presets as P

NAMEN = list(C.PRESETS)


def test_jedes_preset_hat_hilfetext_und_alle_schluessel():
    assert set(C.PRESET_HELP) == set(C.PRESETS)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name].strip()


def test_jedes_preset_liegt_in_den_reglergrenzen():
    for name, pr in C.PRESETS.items():
        assert C.L_MIN <= pr["l"] <= C.L_MAX, name
        assert C.N_MIN <= pr["n"] <= pr["l"] - 1, name
        assert C.VMAX_MIN <= pr["vmax"] <= C.VMAX_MAX, name
        assert C.P_MIN <= pr["p"] <= C.P_MAX, name
        assert abs(pr["p"] / C.P_STEP - round(pr["p"] / C.P_STEP)) < 1e-9, name
        assert pr["start"] in C.STARTS, name
        assert C.VORAB_MIN <= pr["vorab"] <= C.VORAB_MAX and pr["vorab"] % C.VORAB_STEP == 0, name
        assert 0 <= pr["seed"] <= C.SEED_MAX, name


def test_das_erste_preset_gleicht_den_standardwerten():
    pr = C.PRESETS[NAMEN[0]]
    for key, state_key in P.PRESET_KEYS.items():
        assert pr[key] == P.SETTING_SPECS[state_key].default, key


def test_namen_sind_verschieden_und_ohne_unerlaubte_woerter():
    assert len(set(NAMEN)) == len(NAMEN)
    for name in NAMEN + list(C.PRESET_HELP.values()):
        for verboten in ("trägt", "tragen", "Schwanz", "Saatwert", "geplant", "folgt"):
            assert verboten not in name


def _analyse(name):
    pr = C.PRESETS[name]
    return pr, XP.ring_analyse(pr["l"], pr["n"], pr["vmax"], pr["p"], pr["start"], pr["vorab"], pr["seed"])


def test_stau_durch_zufallsbremsung_zeigt_haltende_fahrzeuge():
    pr, a = _analyse("Stau durch Zufallsbremsung (p = 0,3)")
    assert (a["feld"] == 0).any()                   # im Bild steht ein Fahrzeug
    assert a["f0"] > 0.05 and a["f0_bild"] > 0      # und im Mittel über 20 Starts
    assert a["J"] < EV.fluss_formel_p0(pr["n"] / pr["l"], pr["vmax"])      # der Fluss liegt unter dem Wert ohne Zufallsbremsung


def test_regel_184_anfahrwelle_faehrt_ein_fahrzeug_je_schritt_an():
    pr, a = _analyse("Regel 184: Anfahrwelle")
    assert pr["vmax"] == 1 and pr["p"] == 0 and pr["start"] == "block"
    feld = a["feld"]
    # Zeile 0: der Block steht; in jeder weiteren Zeile fahren mehr Fahrzeuge, bis genau min(N, L - N) fahren
    zeile0 = feld[0]
    assert (zeile0 >= 0).sum() == pr["n"] and (zeile0[zeile0 >= 0] == 0).all()
    fahrend = [(feld[t] > 0).sum() for t in range(feld.shape[0])]
    assert fahrend[1] == 1 and fahrend[2] == 2                                  # ein Fahrzeug je Schritt kommt hinzu
    assert fahrend[pr["n"]] == min(pr["n"], pr["l"] - pr["n"]) and fahrend[-1] == min(pr["n"], pr["l"] - pr["n"])


def test_freier_verkehr_hat_keinen_stau_und_fluss_gleich_formel():
    pr, a = _analyse("Freier Verkehr (p = 0, ρ = 0,1)")
    assert a["f0"] == 0 and not (a["feld"] == 0).any()
    assert a["J"] == pytest.approx(0.5, abs=1e-12) and a["J_se"] == 0


def test_maximum_des_flusses_ist_fuenf_sechstel_bei_ein_sechstel():
    pr, a = _analyse("Maximum des Flusses (p = 0, ρ = 1/6)")
    assert pr["n"] / pr["l"] == pytest.approx(1 / 6)
    assert a["J"] == pytest.approx(5 / 6, abs=1e-12)
    assert a["f0"] == 0


def test_anfangsstau_bleibt_zeigt_stehende_fahrzeuge_bei_p_0():
    pr, a = _analyse("Anfangsstau bleibt (p = 0, zufälliger Start)")
    assert pr["p"] == 0 and pr["start"] == "zufall"
    assert a["f0"] > 0.02 and (a["feld"] == 0).any()
    assert a["J"] == pytest.approx(min(5 * 0.3, 0.7), abs=1e-9)                # der Fluss gleicht der Formel, der Stau steht trotzdem


def test_dichter_verkehr_hat_mindestens_die_zaehlgrund_untergrenze():
    pr, a = _analyse("Dichter Verkehr (ρ = 0,7, p = 0)")
    assert pr["n"] / pr["l"] > 0.5
    assert a["f0"] >= EV.stau_untergrenze(pr["n"], pr["l"]) - 1e-9
    assert a["J"] == pytest.approx(0.3, abs=1e-9)


@pytest.mark.parametrize("name", NAMEN)
def test_verdikt_jedes_presets_ist_nicht_warnend(name):
    pr, a = _analyse(name)
    kind, text = EV.verdict_ring(pr["l"], pr["n"], pr["vmax"], pr["p"], C.START_NAMEN[pr["start"]], a["J_bild"], a["J"], a["J_se"], a["f0"], a["q"], C.MITTEL_STARTS, C.MITTEL_SCHRITTE, pr["vorab"])
    assert kind in ("success", "info"), text


def test_begrenzen_klemmt_und_rastet_ein():
    spec = P.SETTING_SPECS
    assert P._begrenzen(spec["l_slider"], 5) == C.L_MIN and P._begrenzen(spec["l_slider"], 10 ** 6) == C.L_MAX
    assert P._begrenzen(spec["p_slider"], 0.33) == 0.35 and P._begrenzen(spec["p_slider"], 9) == 0.5 and P._begrenzen(spec["p_slider"], -1) == 0.0
    assert P._begrenzen(spec["vorab_slider"], 340) == 300 and P._begrenzen(spec["vorab_slider"], 99999) == 2000
    assert P._begrenzen(spec["start_select"], "unsinn") == C.DEFAULT_START and P._begrenzen(spec["start_select"], "block") == "block"
    assert np.isfinite(P._begrenzen(spec["seed_input"], 5))
