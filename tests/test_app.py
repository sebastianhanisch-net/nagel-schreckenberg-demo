"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# --- Ergänzungen dieser Demo (der Anfang der Datei ist die Vorlage) -----------------------------------------------------------------------------

def test_app_hat_sechs_experimente_und_grenzen():
    at = _fresh_app()
    assert at.title and "Zufallsbremsung" in at.title[0].value
    assert len(at.subheader) == 7      # sechs Experimente und „Wo die Annahmen enden“
    assert not at.error, [e.value for e in at.error]


def test_jeder_live_knopf_rechnet_ohne_fehler():
    """Live-Knöpfe der Experimente 2 (nur bei L = 400 oder grobem Raster), 4 und 5 (nur für Zellen mit L <= 400)."""
    szenarien = []
    at = _fresh_app()
    assert any(AUTOPLAY_MARKER in b.label for b in at.button)                  # Experiment 4 im Standardzustand
    at.select_slider(key="e2_raster").set_value(0.02).run(timeout=TIMEOUT)     # Experiment 2 bei L = 1200 und Raster 0,02
    szenarien.append(at)
    at = _fresh_app()
    at.radio(key="e2_L").set_value(400).run(timeout=TIMEOUT)                    # Experiment 2 bei L = 400 und Raster 0,01
    szenarien.append(at)
    at = _fresh_app()
    zellen = [z for z in at.selectbox(key="e5_zelle").options]
    at.selectbox(key="e5_zelle").select_index(5).run(timeout=TIMEOUT)           # Experiment 5: Zelle mit L = 100
    szenarien.append(at)
    assert len(zellen) == 14
    for at in szenarien:
        for label in [b.label for b in at.button if AUTOPLAY_MARKER in b.label]:
            at.button[[b.label for b in at.button].index(label)].click().run(timeout=TIMEOUT)
            assert not at.exception, (label, [str(e) for e in at.exception])
        assert [k for k in at.session_state if str(k).startswith("live_")], "kein Ergebnis einer Live-Rechnung"


AUSWAHL = {   # Art, Schlüssel -> erste und letzte Option
    ("select_slider", "e2_p"): (0.0, 0.5), ("select_slider", "e2_raster"): (0.05, 0.01), ("select_slider", "e3_p"): (0.0, 0.5), ("select_slider", "e4_L"): (50, 3200),
    ("selectbox", "start_select"): ("gleichmaessig", "block"), ("selectbox", "e1_form"): ("block", "zufall"),
    ("radio", "e2_L"): (400, 1200), ("radio", "e3_start"): ("gleichmaessig", "zufall"),
}


def test_every_select_slider_radio_and_selectbox_at_first_and_last_option_does_not_raise():
    for (art, key), werte in AUSWAHL.items():
        for wert in werte:
            at = _fresh_app()
            getattr(at, art)(key=key).set_value(wert).run(timeout=TIMEOUT)
            assert not at.exception, (art, key, wert, [str(e) for e in at.exception])


def test_auswahl_der_zellen_in_experiment_4_und_5_an_den_enden():
    import nsr_tabellen as T

    at = _fresh_app()
    at.selectbox(key="e4_zelle").set_value(list(T.LAENGE_ZELLEN)[-1]).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    at = _fresh_app()
    w = at.selectbox(key="e5_zelle")
    w.select_index(len(w.options) - 1).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
