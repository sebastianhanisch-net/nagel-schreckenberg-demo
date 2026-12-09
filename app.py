"""Zufallsbremsung im Zellraum: Regel 184 und Nagel-Schreckenberg auf dem Ring
Sebastian Hanisch - Operations Research und Machine Learning

Fluss, Stau-Anteil und Einschwingzeit eines Ring-Verkehrsmodells (Zellularautomat) und was dabei an Raster, Ringlänge, Anfangszustand und Stau-Kriterium hängt.
Aufbau nach DEMO-PLAYBOOK §2: fester Kopf, Schnellstart in der Seitenleiste, sechs Experimente mit Verdikt, Grenzen, Formeln.

Lauffähig mit: streamlit run app.py
"""

import time

import numpy as np
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import nsr_constants as C
import nsr_evaluation as EV
import nsr_experimente as XP
import nsr_tabellen as T
import nsr_visualization as V
from nsr_layout import dunkles_design, kopf_css
from nsr_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Zufallsbremsung im Zellraum – Sebastian Hanisch", layout="wide")


# --- zwischengespeicherte Rechnungen (der Schlüssel enthält alle Eingaben inklusive Zufalls-Seed) ----------------------------------------------

@st.cache_data(show_spinner=False)
def _ring(L, N, vmax, p, start, vorab, seed):
    return XP.ring_analyse(L, N, vmax, p, start, vorab, seed)


@st.cache_data(show_spinner=False)
def _e1(L, N, form, seed):
    return XP.e1_lauf(L, N, form, seed)


@st.cache_data(show_spinner=False)
def _e3(start, p, N):
    return XP.e3_lauf(start, p, N)


@st.cache_data(show_spinner=False)
def _e6(L, N, p):
    return XP.e6_lauf(L, N, p)


def _verdict(kind_text):
    kind, text = kind_text
    getattr(st, kind)(text)


def _live_knopf(schluessel, beschriftung, rechnen):
    """Knopf für eine Live-Rechnung (höchstens etwa 10 s): Ergebnis und Wanduhrzeit bleiben im Session State, solange die Eingaben gleich sind."""
    if st.button(beschriftung, key=f"btn_{schluessel}"):
        t0 = time.perf_counter()
        with st.spinner("Rechnet …"):
            ergebnis = rechnen()
        st.session_state[f"live_{schluessel}"] = (ergebnis, time.perf_counter() - t0)
    return st.session_state.get(f"live_{schluessel}")


# --- Kopf, Einleitung -------------------------------------------------------------------------------------------------------------------------

st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🚗 Zufallsbremsung im Zellraum")
st.markdown(
    """
**Regel 184 und Nagel-Schreckenberg** auf einem **Ring**: Fahrzeuge fahren in Zellen hintereinander her, ohne Ein- und Ausfahrten. Bei **Regel 184** fährt jedes Fahrzeug eine Zelle,
wenn die nächste frei ist; im **Nagel-Schreckenberg-Modell** (NaSch) sind Geschwindigkeiten bis v_max erlaubt, und jedes Fahrzeug **trödelt** (bremst zufällig, „Zufallsbremsung“) mit Wahrscheinlichkeit p.
Gemessen werden der **Fluss** (Fahrzeuge je Zelle und Schritt), der **Stau-Anteil** und die **Einschwingzeit**, und was davon an Raster, Ringlänge, Anfangszustand und Stau-Kriterium hängt.
Alles ist ein Modell mit erfundenen Zahlen: keine Aussage über reale Straßen, keine Beratung.

Direkt darunter erklärt der Expander **💬 In einfachen Worten** das Thema ohne Formeln. Weiter unten: sechs **🔬 Experimente** mit Verdikt, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zufallsbremsung-stau-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Auf einer Kreisstraße aus lauter gleich langen Abschnitten beschleunigt jedes Auto Schritt für Schritt bis zur erlaubten Höchstgeschwindigkeit und bremst so weit ab, dass es nicht auf das Auto davor auffährt. Dazu kommt der Zufall: Ab und zu bremst ein Auto ohne Grund kurz ab, es trödelt. Dann muss das Auto dahinter abbremsen, wenn seine Lücke dadurch zu klein wird, und bei dichtem Verkehr kann sich das nach hinten fortsetzen. So kann ein Stau ohne Unfall und ohne Baustelle entstehen. Die Demo misst, wie viel Verkehr fließt und wie viele Autos stehen, und ihre Messtabellen zeigen, was davon an der Ringlänge, am Anfangszustand und an der Definition von Stau hängt. Alles ist ein Modell mit erfundenen Zahlen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/zufallsbremsung-stau-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Modell", expanded=True):
    st.markdown(
        """
1. **Der Ring.** L Zellen im Kreis, N Fahrzeuge, Dichte ρ = N / L. Alle Fahrzeuge fahren in dieselbe Richtung und werden **gleichzeitig** aktualisiert (parallele Aktualisierung); sie überholen nicht und stoßen nicht zusammen.
2. **Regel 184.** Ein Fahrzeug fährt eine Zelle weiter, wenn die Zelle vor ihm frei ist, sonst bleibt es stehen. Als Tabelle über (links, Mitte, rechts) ist das die Wolfram-Nummer 184.
3. **Nagel-Schreckenberg (NaSch).** Jedes Fahrzeug hat eine Geschwindigkeit v von 0 bis v_max und macht je Schritt vier Dinge nacheinander: **(1) beschleunigen** v ← min(v + 1, v_max); **(2) abbremsen** auf die Lücke, v ← min(v, Lücke);
   **(3) trödeln:** mit Wahrscheinlichkeit p v ← v − 1, nur wenn v > 0; **(4) fahren**, v Zellen weit. v_max = 1 und p = 0 ist Regel 184.
4. **Gemessen wird** (überall gleich): **Fluss J** = Summe der Geschwindigkeiten je Zelle und Schritt, **Stau-Anteil f0** = Anteil der Fahrzeuge mit v = 0 im Zeitmittel, **Staulänge q** = längste Folge aufeinanderfolgender stehender Fahrzeuge;
   mehrere unabhängige Starts, Standardfehler über die Starts. „Stau“ steht nie ohne Kriterium: hier heißt „hält an“ nur v = 0.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

# --- Seitenleiste -----------------------------------------------------------------------------------------------------------------------------

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Ring und Fahrzeuge**")
    L = st.slider("Ringlänge L (Zellen)", *bounds("l_slider"), key="l_slider", help="Zahl der Zellen des Rings.")
    st.session_state["n_slider"] = int(min(max(st.session_state["n_slider"], C.N_MIN), L - 1))      # N <= L - 1, vor dem Zeichnen des Reglers
    N = st.slider("Fahrzeuge N", C.N_MIN, L - 1, key="n_slider", help="Dichte ρ = N / L.")
    vmax = st.slider("Höchstgeschwindigkeit v_max (Zellen je Schritt)", *bounds("vmax_slider"), key="vmax_slider", help="v_max = 1 und p = 0 ist Regel 184.")
    p = st.slider("Trödelwahrscheinlichkeit p", C.P_MIN, C.P_MAX, step=C.P_STEP, key="p_slider", help="Wahrscheinlichkeit, mit der ein fahrendes Fahrzeug je Schritt um 1 langsamer wird.")
    st.markdown("**Anfang**")
    start = st.selectbox("Anfangszustand", C.STARTS, key="start_select", format_func=lambda k: C.START_NAMEN[k])
    vorab = st.slider("Einschwingschritte vor dem Bild", *bounds("vorab_slider"), step=C.VORAB_STEP, key="vorab_slider",
                      help="So viele Schritte läuft der Ring, bevor das Bild beginnt und die Kennzahlen gemessen werden.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1,
                           help="Wirkt bei zufälligem Start und bei p > 0; bei gleichmäßigem oder Block-Start und p = 0 läuft der Ring ohne Zufall.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"l_slider": int(L), "n_slider": int(N), "vmax_slider": int(vmax), "p_slider": float(p), "start_select": start, "vorab_slider": int(vorab), "seed_input": int(seed)})

# --- Ergebnis (Hauptansicht) ----------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Der Ring")
a = _ring(int(L), int(N), int(vmax), round(float(p), 2), start, int(vorab), int(seed))
rho = N / L
m1, m2, m3, m4 = st.columns(4)
m1.metric("Dichte ρ = N / L", f"{rho:.3f}".replace(".", ","), delta=f"N = {N}, L = {L}", delta_color="off")
m2.metric("Fluss J (Mittel über 20 Starts)", f"{a['J']:.4f}".replace(".", ","), delta=f"± {a['J_se']:.4f}".replace(".", ",") + " (Standardfehler)", delta_color="off")
m3.metric("Stau-Anteil f0", f"{a['f0']:.3f}".replace(".", ","), delta="Anteil der Fahrzeuge mit v = 0", delta_color="off")
m4.metric("Staulänge q", f"{a['q']:.1f}".replace(".", ","), delta="mittlere längste Folge stehender Fahrzeuge", delta_color="off")
st.plotly_chart(V.raum_zeit_nasch(a["feld"], int(vmax), f"Raum-Zeit-Bild: ein Lauf, {C.T_BILD} Schritte nach {vorab} Einschwingschritten"), width="stretch", key="main_chart")
st.caption(
    f"Waagerecht die {L} Zellen des Rings, nach unten die Zeit (Zeile = Zustand nach t Schritten, die oberste Zeile ist der Zustand vor dem ersten Schritt). Hellgrau: freie Zelle; Farbe: Fahrzeug mit Geschwindigkeit v (rot: v = 0, steht). "
    f"Im Bild laufen Bremswellen als schräge Linien nach hinten (links oben nach rechts unten). Im Bild: Fluss {a['J_bild']:.3f} und Stau-Anteil {a['f0_bild']:.3f} dieses einen Laufs über seine {C.T_BILD} Schritte; "
    f"die Kennzahlen oben mitteln über {C.MITTEL_STARTS} unabhängige Starts mit je {C.MITTEL_SCHRITTE} Schritten nach den {vorab} Einschwingschritten.".replace(".", ",")
)

st.markdown("## ❓ Kernfrage: Wann steht der Verkehr, und woran hängt die Antwort?")
_verdict(EV.verdict_ring(L, N, vmax, p, C.START_NAMEN[start], a["J_bild"], a["J"], a["J_se"], a["f0"], a["q"], C.MITTEL_STARTS, C.MITTEL_SCHRITTE, vorab))

st.markdown("---")

# =============================================================================================================================================
# Experiment 1: Regel 184
# =============================================================================================================================================
st.subheader("🔬 Experiment 1: Regel 184, Welle und Wahrheit")
st.caption(
    "Regel 184 auf dem Ring: nach der Einschwingzeit fahren in jedem Schritt genau min(N, L − N) Fahrzeuge, der Fluss je Zelle ist min(ρ, 1 − ρ). Hier: ein Lauf von 3 L Schritten; "
    f"die größte Einschwingzeit über alle 2^L Zustände ist für L ≤ {C.E1_ENUM_MAX} eingefroren (Aufzählung, `tools/nsr_make_tables.py --check`), für größere Ringe der größte Wert über {C.E1_STARTS} Zufallsstarts."
)
c1, c2, c3, c4 = st.columns(4)
e1_L = c1.slider("Ringlänge L", C.E1_L_MIN, C.E1_L_MAX, C.E1_DEFAULT_L, key="e1_L")
st.session_state["e1_N"] = int(min(max(st.session_state.get("e1_N", 6), 1), e1_L - 1))
e1_N = c2.slider("Fahrzeuge N", 1, e1_L - 1, key="e1_N")
e1_form = c3.selectbox("Anfangszustand", C.E1_FORMEN, key="e1_form", format_func=lambda k: C.E1_NAMEN[k])
e1_seed = c4.number_input("Zufalls-Seed", 0, C.SEED_MAX, 35, key="e1_seed", step=1, help="Wirkt nur beim zufälligen Anfangszustand und bei der Zufallsstichprobe für L > 14.")
e1 = _e1(int(e1_L), int(e1_N), e1_form, int(e1_seed))
zeigen = min(3 * e1_L, 2 * e1_L + 20)
st.plotly_chart(V.raum_zeit_regel184(e1["feld"][:zeigen], f"Regel 184: {zeigen} Schritte, L = {e1_L}, N = {e1_N}, Anfangszustand {C.E1_NAMEN[e1_form]}"), width="stretch", key="e1_raumzeit")
st.plotly_chart(V.fahrer_figur(e1["fahrer"][:zeigen], e1["m"], e1["t_ein"]), width="stretch", key="e1_fahrer")
_verdict(EV.verdict_regel184(e1_L, e1_N, e1["t_ein"], e1["m"], e1["groesst"], e1["formel"], e1["quelle"], e1["starts"]))
if e1_form == "block":
    st.caption("Block: Das Fahrzeug j (vorn = 0) fährt im Schritt j zum ersten Mal; die Anfahrwelle läuft ein Fahrzeug je Schritt nach hinten.")

st.markdown("---")

# =============================================================================================================================================
# Experiment 2: Fundamentaldiagramm
# =============================================================================================================================================
st.subheader("🔬 Experiment 2: Fundamentaldiagramm mit Zufallsbremsung")
st.caption(
    "Fluss J gegen die Dichte ρ (Anfangszustand: zufällige Plätze, v = 0; v_max = 5 in den eingefrorenen Messungen). Eingefroren (sofort): Raster 0,01 bei L = 1200 (60 Starts, zwei Zufalls-Seed-Mengen A und B) und L = 400 (60 Starts, Menge A), "
    "4000 Schritte Einschwingen, 2000 Messen. Live per Knopf: 16 Starts, 3000 + 1500 Schritte, beliebiges p und v_max; bei L = 1200 nur auf dem Raster 0,05 oder 0,02."
)
d1, d2, d3, d4 = st.columns(4)
e2_p = d1.select_slider("Trödelwahrscheinlichkeit p", options=[round(0.05 * k, 2) for k in range(11)], value=0.3, key="e2_p")
e2_vmax = d2.slider("v_max", 1, 5, 5, key="e2_vmax")
e2_L = d3.radio("Ringlänge L", C.E2_LS, index=1, key="e2_L", horizontal=True)
e2_raster = d4.select_slider("Raster der Dichten", options=list(C.E2_RASTER), value=0.01, key="e2_raster", format_func=lambda r: f"{r:.2f}".replace(".", ","))
gefroren = XP.e2_eingefroren(e2_p, e2_vmax, e2_L)
live_schluessel = f"e2_{e2_p}_{e2_vmax}_{e2_L}_{e2_raster}"
serien, zeilen_gewaehlt = [], None
if gefroren is not None:
    zeilen_gewaehlt = EV.raster_teilmenge(gefroren, e2_raster)
    serien.append((f"eingefroren, Menge A (L = {e2_L})", gefroren, C.COLOR_LINE, "circle"))
    if e2_L == T.FEIN_L:
        serien.append(("eingefroren, Menge B (L = 1200)", T.fein_zeilen("B", e2_p, e2_L), C.COLOR_LINE2, "diamond"))
live = None
if XP.e2_live_erlaubt(e2_L, e2_raster):
    n_dichten = len(XP.e2_dichten(e2_L, e2_raster))
    live = _live_knopf(live_schluessel, f"▶ Live nachrechnen (L = {e2_L}, Raster {e2_raster:.2f}, {n_dichten} Dichten; meist unter 10 s)".replace(".", ","),
                       lambda: XP.e2_live(e2_L, e2_p, e2_vmax, e2_raster))
else:
    st.info("Live auf dem Raster 0,01 nur bei L = 400: bei L = 1200 würde ein Klick länger als etwa 10 s rechnen. Wähle L = 400 oder das Raster 0,02 oder 0,05.")
if live is not None:
    serien.append((f"live (16 Starts, {live[1]:.1f} s)".replace(".", ","), live[0], C.COLOR_STEHT, "x"))
    if zeilen_gewaehlt is None:
        zeilen_gewaehlt = live[0]
if not serien:
    st.info(f"Für p = {e2_p:.2f} und v_max = {e2_vmax} gibt es keine eingefrorene Messung (nur v_max = 5 und p ∈ {{0; 0,05; 0,1; 0,2; 0,3; 0,4; 0,5}}; bei L = 400 nur p > 0): „Live nachrechnen“ drücken.".replace(".", ","))
else:
    st.plotly_chart(V.fundamental_figur(serien, e2_vmax, e2_p, True, f"Fluss gegen Dichte (L = {e2_L}, p = {e2_p:.2f}, v_max = {e2_vmax})".replace(".", ",")), width="stretch", key="e2_chart")
if zeilen_gewaehlt:
    zeilen05 = EV.raster_teilmenge(zeilen_gewaehlt, 0.05) if e2_raster != 0.05 else zeilen_gewaehlt
    if gefroren is not None:
        zeilen05 = EV.raster_teilmenge(gefroren, 0.05)
    nu = None
    if gefroren is not None and e2_L == T.FEIN_L and e2_raster == 0.01 and e2_p > 0:
        t005 = T.lade("fein005")
        z005 = [t005[(e2_p, N_)] for (p_, N_) in t005 if p_ == e2_p]
        nu = EV.nicht_unterscheidbar(sorted(z005, key=lambda z: z["rho"]))
    ref = None
    if e2_L == T.L400_L and e2_p > 0 and e2_vmax == 5 and e2_p in T.FEIN_PS:
        mm = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", e2_p, T.FEIN_L), 0.01))
        ref = (mm["rho"], mm["J"])
    _verdict(EV.verdict_fundamental(e2_L, e2_p, e2_vmax, e2_raster, zeilen_gewaehlt, zeilen05, ref, nu))
    if e2_p == 0 and e2_vmax == 5:
        st.caption("Fall ohne Zufallsbremsung: Das Maximum der Formel liegt bei ρ = 1/6 mit 5/6; ein Raster mit Schritt 0,05 trifft 1/6 nicht und zeigt 0,8 bei 0,20 (Rastereffekt). Der Punkt bei ρ = 1/6 (L = 1200) steht zusätzlich in der eingefrorenen Messung.")
    if gefroren is not None and e2_L == T.FEIN_L:
        st.caption("Zwei Zufalls-Seed-Mengen (A, B) liegen innerhalb ihrer Standardfehler übereinander; die Lage des Maximums ist die auf dem gewählten Raster, genauer als ± Raster/2 ist sie hier nicht ausgewiesen.")

st.markdown("---")

# =============================================================================================================================================
# Experiment 3: Stau aus dem Nichts?
# =============================================================================================================================================
st.subheader("🔬 Experiment 3: Stau aus dem Nichts?")
st.caption(
    f"Ring mit L = {C.E3_L} Zellen, v_max = 5, {C.E3_STARTS} Starts. Zeit bis zum ersten Halt (Grenze {C.E3_GRENZE} Schritte; „halten an“ heißt nur v = 0) und, nach {C.E3_T0} Schritten Einschwingen, Stau-Anteil f0 und Staulänge q über {C.E3_T1} Schritte. "
    "Zwei Anfangszustände: gleichmäßig verteilt (v = v_max) und zufällige Plätze (v = 0)."
)
f1, f2, f3 = st.columns(3)
e3_start = f1.radio("Anfangszustand", ("gleichmaessig", "zufall"), key="e3_start", format_func=lambda k: C.START_NAMEN[k], horizontal=False)
e3_p = f2.select_slider("Trödelwahrscheinlichkeit p", options=[round(0.05 * k, 2) for k in range(11)], value=0.0, key="e3_p")
e3_rho = f3.slider("Dichte ρ", 0.05, C.E3_RHO_MAX, 0.3, step=0.05, key="e3_rho")
e3_N = max(1, int(round(e3_rho * C.E3_L)))
t0 = time.perf_counter()
with st.spinner("Rechnet (meist unter 5 s) …"):
    e3 = _e3(e3_start, e3_p, e3_N)
_verdict(EV.verdict_stau(e3_start, C.E3_L, e3_N, e3_p, C.E3_STARTS, C.E3_GRENZE, e3["angehalten"], e3["median_halt"], e3["f0"], e3["f0_max_start"], e3["q"], C.E3_T0, C.E3_T1))
st.markdown("**Eingefroren: p = 0, L = 1000, 40 Starts, 5 Fenster zu 2000 Schritten (Stau-Anteil f0 im letzten Fenster, Zufalls-Seed-Mengen A und B)**")
zeilen_p0 = []
for r in T.P0_RHOS:
    N_ = int(round(r * T.P0_L))
    zeilen_p0.append({
        "ρ": r, "N": N_,
        "zufällig A": T.p0_fenster("A", r, "zufall")[-1][2], "zufällig B": T.p0_fenster("B", r, "zufall")[-1][2],
        "gleichmäßig A": T.p0_fenster("A", r, "gleichmaessig")[-1][2], "gleichmäßig B": T.p0_fenster("B", r, "gleichmaessig")[-1][2],
        "Untergrenze (2N − L)/N": EV.stau_untergrenze(N_, T.P0_L),
    })
st.dataframe(
    zeilen_p0, hide_index=True, width="stretch",
    column_config={k: st.column_config.NumberColumn(k, format="%.3f") for k in ("zufällig A", "zufällig B", "gleichmäßig A", "gleichmäßig B", "Untergrenze (2N − L)/N")} | {"ρ": st.column_config.NumberColumn("ρ", format="%.2f")},
)
st.caption("Bei ρ ≤ 0,5 und gleichmäßigem Start ist f0 = 0: ohne Zufallsbremsung hält kein Fahrzeug an. Ein zufälliger Start behält bei ρ von 0,2 bis 0,5 einen Stau, bei ρ = 0,1 in diesen 40 Starts keinen; bei ρ > 0,5 stehen auch aus gleichmäßigem Start mindestens (2N − L)/N der Fahrzeuge.")

st.markdown("---")

# =============================================================================================================================================
# Experiment 4: Wie groß muss der Ring sein?
# =============================================================================================================================================
st.subheader("🔬 Experiment 4: Wie groß muss der Ring sein?")
st.caption(
    "Fluss J bei v_max = 5 gegen die Ringlänge, in fünf Zellen (p, ρ), Zufalls-Seed-Mengen A und B (eingefroren: 100 Starts bei L ≤ 800, 40 bei L = 1600, 24 bei L = 3200; 6000 Schritte Einschwingen, 3000 Messen). Bezug: der Wert bei L = 3200. "
    f"Live per Knopf für L ≤ {C.E4_LIVE_MAX_L} (40 Starts, 6000 + 3000 Schritte)."
)
e4a, e4b = st.columns(2)
zellen4 = list(T.LAENGE_ZELLEN)
e4_zelle = e4a.selectbox("Zelle (p, ρ)", zellen4, key="e4_zelle", format_func=lambda z: f"p = {z[0]:.1f}, ρ = {z[1]:.2f}".replace(".", ","))
e4_L = e4b.select_slider("Ringlänge L", options=list(T.LAENGE_LS), value=100, key="e4_L")
ze_a = T.laenge_zeilen("A", e4_zelle[0], e4_zelle[1])
ze_b = T.laenge_zeilen("B", e4_zelle[0], e4_zelle[1])
ref_a = ze_a[-1]
zeile_a = next(z for z in ze_a if z["L"] == e4_L)
serien4 = [("Menge A", [(z["L"], z["J"], z["J_se"]) for z in ze_a], C.COLOR_LINE), ("Menge B", [(z["L"], z["J"], z["J_se"]) for z in ze_b], C.COLOR_LINE2)]
live4 = None
if e4_L <= C.E4_LIVE_MAX_L:
    live4 = _live_knopf(f"e4_{e4_zelle}_{e4_L}", f"▶ Live nachrechnen (L = {e4_L}, 40 Starts; meist unter 5 s)",
                        lambda: XP.e4_live(e4_L, e4_zelle[0], e4_zelle[1]))
else:
    st.caption(f"Live nur für L ≤ {C.E4_LIVE_MAX_L}; für L = {e4_L} zeigt die Abbildung die eingefrorene Messung.")
if live4 is not None:
    serien4.append((f"live (Zufalls-Seed-Menge der App, {live4[1]:.1f} s)".replace(".", ","), [(e4_L, live4[0]["J"], live4[0]["J_se"])], C.COLOR_STEHT))
st.plotly_chart(V.laenge_figur(serien4, e4_L, ref_a["J"]), width="stretch", key="e4_chart")
_verdict(EV.verdict_laenge(e4_L, e4_zelle[0], e4_zelle[1], zeile_a["J"], ref_a["J"], zeile_a["q"], ref_a["q"]))
if live4 is not None:
    x_live = 100 * (live4[0]["J"] / ref_a["J"] - 1)
    st.caption(f"Live: J = {live4[0]['J']:.4f} ± {live4[0]['J_se']:.4f}, {x_live:+.1f} % gegen den eingefrorenen Wert bei L = 3200 (Menge A).".replace(".", ","))
st.caption(
    "Die längste Staulänge q ist ein Maximum über alle Staus des Rings; mit L wächst auch deren Zahl, und ein Maximum über mehr Staus wächst auch bei (nahezu) gleicher Verteilung der Staugrößen (Erklärung, nicht gemessen). "
    "Der Stau-Anteil f0 sättigt dagegen."
)

st.markdown("---")

# =============================================================================================================================================
# Experiment 5: Stationär?
# =============================================================================================================================================
st.subheader("🔬 Experiment 5: Stationär? Einschwingzeit und Anfangszustand")
st.caption(
    "Fluss J und Stau-Anteil f0 je Fenster zu 1000 Schritten (bei p = 0 zu 2000), 40 Starts, v_max = 5, ab dem Anfangszustand ohne Einschwingen: zufällige Plätze mit v = 0 gegen gleichmäßige Verteilung mit v = v_max. "
    f"Eingefroren: Zellen mit p > 0 (12 Fenster) und p = 0, L = 1000 (5 Fenster, Zufalls-Seed-Menge A). Live per Knopf für Zellen mit L ≤ {C.E5_LIVE_MAX_L} (20 Starts, {C.E5_LIVE_FENSTER} Fenster)."
)
zellen5 = [("p>0",) + z for z in T.START_ZELLEN] + [("p0", T.P0_L, 0.0, r) for r in (0.1, 0.2, 0.3, 0.4, 0.5)]
e5_zelle = st.selectbox("Zelle (L, p, ρ)", zellen5, index=0, key="e5_zelle", format_func=lambda z: f"L = {z[1]}, p = {z[2]:.1f}, ρ = {z[3]:.2f}".replace(".", ","))
art5, L5, p5, rho5 = e5_zelle
if art5 == "p>0":
    fz = T.start_fenster("zufall", L5, p5, rho5)
    fg = T.start_fenster("gleichmaessig", L5, p5, rho5)
    breite5 = T.START_BREITE
else:
    fz = T.p0_fenster("A", rho5, "zufall")
    fg = T.p0_fenster("A", rho5, "gleichmaessig")
    breite5 = T.P0_BREITE
serien5 = [("zufälliger Start, v = 0", fz, C.COLOR_LINE), ("gleichmäßiger Start, v = v_max", fg, C.COLOR_LINE2)]
live5 = None
if art5 == "p>0" and L5 <= C.E5_LIVE_MAX_L:
    live5 = _live_knopf(f"e5_{L5}_{p5}_{rho5}", f"▶ Live nachrechnen (L = {L5}, {C.E5_LIVE_FENSTER} Fenster, 20 Starts; meist unter 5 s)", lambda: XP.e5_live(L5, p5, rho5))
if live5 is not None:
    serien5 += [(f"live: zufällig ({live5[1]:.1f} s)".replace(".", ","), live5[0]["zufall"], C.COLOR_STEHT), ("live: gleichmäßig", live5[0]["gleichmaessig"], "#e08214")]
g1, g2 = st.columns(2)
g1.plotly_chart(V.fenster_figur(serien5, breite5, "Fluss J je Fenster", "J"), width="stretch", key="e5_J")
g2.plotly_chart(V.fenster_figur(serien5, breite5, "Stau-Anteil f0 je Fenster", "f0"), width="stretch", key="e5_f0")
a_ = fz[-1]
b_ = fg[-1]
_verdict(EV.verdict_einschwing(L5, p5, rho5, "zufälliger Start", "gleichmäßiger Start", a_[0], a_[1], b_[0], b_[1], EV.erstes_fenster_im_band(fz), EV.erstes_fenster_im_band(fg), breite5,
                               (a_[2], b_[2]) if art5 == "p0" else None))
st.caption("Block-Start wurde hier nicht gemessen. „Kein Unterschied nachweisbar“ heißt: höchstens 3 Standardfehler der Differenz im letzten Fenster, in dieser Zelle und bei diesem v_max; ein kleinerer Unterschied ist damit nicht ausgeschlossen.")

st.markdown("---")

# =============================================================================================================================================
# Experiment 6: exakte Wahrheit
# =============================================================================================================================================
st.subheader("🔬 Experiment 6: Exakte Wahrheit auf einem kleinen Ring (v_max = 1)")
st.caption(
    "Bei v_max = 1 fährt jedes Fahrzeug mit freier Zelle davor unabhängig mit Wahrscheinlichkeit 1 − p; der Zustand ist das Besetzungsmuster. Die stationäre Verteilung dieser Markow-Kette löst ein dünn besetztes lineares Gleichungssystem "
    "(`scipy.sparse.linalg.spsolve`); daraus der exakte Fluss, hier neben der Formel des unendlichen Rings (aus der Literatur, Zusammenfassung gelesen) und einer Simulation (200 Starts)."
)
h1, h2, h3 = st.columns(3)
e6_L = h1.slider("Ringlänge L", C.E6_L_MIN, C.E6_L_MAX, C.E6_DEFAULT_L, key="e6_L")
st.session_state["e6_N"] = int(min(max(st.session_state.get("e6_N", 5), 1), e6_L - 1))
e6_N = h2.slider("Fahrzeuge N", 1, e6_L - 1, key="e6_N")
e6_p = h3.slider("Trödelwahrscheinlichkeit p", C.E6_P_MIN, C.E6_P_MAX, C.E6_DEFAULT_P, step=C.E6_P_STEP, key="e6_p")
e6 = _e6(int(e6_L), int(e6_N), round(float(e6_p), 2))
_verdict(EV.verdict_exakt(e6_L, e6_N, e6_p, e6["J"], e6["formel"], e6["J_sim"], e6["J_sim_se"], e6["zustaende"]))
tx = T.lade("exakt")
st.plotly_chart(V.exakt_figur([(L_, tx[(L_,)]["J"]) for L_ in T.EXAKT_LS], tx[(8,)]["formel"]), width="stretch", key="e6_chart")
st.caption("Die Abbildung (eingefroren, ρ = 1/2, p = 1/2) zeigt den exakten Fluss für L = 8 bis 16; L = 16 hat 12 870 Zustände, rechnet länger als 10 s (Messung im README) und steht deshalb nicht im Regler.")

st.markdown("---")

# =============================================================================================================================================
# Grenzen
# =============================================================================================================================================
st.subheader("🚧 Wo die Annahmen enden")
z400 = T.laenge_zeilen("A", 0.5, 0.10)
x100 = 100 * (z400[1]["J"] / z400[-1]["J"] - 1)
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Gemessen oder offen |
|---|---|---|
| **Ring ohne Ein- und Ausfahrten** | Offene Straßen, Auffahrten und Ampeln sind ein anderes Modell. | Hier nicht gemessen. |
| **Parallele Aktualisierung** | Andere Reihenfolgen (asynchron, nacheinander) ändern das Verhalten. | Für Regel 184 und NaSch nicht gemessen. |
| **Eine Spur, kein Überholen** | Zweispurmodelle und Anfahrverzögerung (Slow-to-Start) sind andere Modelle. | Hier nicht gemessen. |
| **Kleiner Ring** | Der Fluss liegt bei p = 0,5, ρ = 0,10 und L = 100 um {x100:.0f} % über dem Wert bei L = 3200 (Menge A, 100 und 24 Starts). | Experiment 4 |
| **Ein Fundamentaldiagramm, eine Kurve** | Maximum und Lage hängen am Raster (5/6 gegen 0,8 bei p = 0), an L, an der Stau-Definition und bei p = 0 am Anfangszustand. | Experimente 2 bis 5 |
| **v_max = 5** | Die eingefrorenen Messungen gelten für v_max = 5; für v_max = 1 gibt es die exakte Rechnung (Experiment 6), andere v_max nur live in Experiment 2. | Experimente 2 bis 6 |
| **Zeit und Zellen ohne Einheiten** | Die Ergebnisse sagen nichts über reale Straßen, Geschwindigkeiten oder Staus. | Modellaussage |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zufallsbremsung-stau-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Ring mit $L$ Zellen und $N$ Fahrzeugen, die Höchstgeschwindigkeit $v_{\max}$ und die Trödelwahrscheinlichkeit $p$. Gesucht sind der Fluss $J$ und der Stau-Anteil $f_0$.

| Symbol | Bedeutung |
|---|---|
| $L$, $N$, $\rho$ | Zahl der Zellen, Zahl der Fahrzeuge, Dichte $N/L$ |
| $l$, $c$, $r$, $c'$ | Zustand der linken Nachbarzelle, der Zelle selbst und der rechten Nachbarzelle vor dem Schritt; Zustand der Zelle nach dem Schritt (Regel 184) |
| $x_i$, $v_i$ | Position und Geschwindigkeit von Fahrzeug $i$ |
| $g_i$ | Lücke vor Fahrzeug $i$: freie Zellen bis zum Fahrzeug davor |
| $v_{\max}$, $p$ | Höchstgeschwindigkeit, Wahrscheinlichkeit zu trödeln |
| $\xi_i$ | Zufallsgröße des Fahrzeugs $i$ mit Werten 0 oder 1; $\xi_i = 1$ (Trödeln) mit Wahrscheinlichkeit $p$ |
| $\mathbf{1}[v_i > 0]$ | Anzeigefunktion: 1, wenn $v_i > 0$, sonst 0 |
| $J$, $f_0$ | Fluss (Fahrzeuge je Zelle und Schritt), Stau-Anteil (Anteil der Fahrzeuge mit $v = 0$) |
| $S$ | Staulänge: längste Folge hintereinander stehender Fahrzeuge, gemittelt über Momentaufnahmen |
| $q$ | $1 - p$, Wahrscheinlichkeit, nicht zu trödeln |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/zufallsbremsung-stau-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben: Ring mit $L$ Zellen, $N$ Fahrzeuge, Dichte $\rho = N/L$, Höchstgeschwindigkeit $v_{\max}$, Trödelwahrscheinlichkeit $p$. Gesucht: Fluss $J$ (Fahrzeuge je Zelle und Schritt), Stau-Anteil $f_0$ (Anteil der Fahrzeuge mit $v=0$, Zeitmittel).

| Symbol | Bedeutung |
|---|---|
| $L$, $N$, $\rho$ | Zahl der Zellen, Zahl der Fahrzeuge, Dichte $N/L$ |
| $x_i$, $v_i$ | Position und Geschwindigkeit von Fahrzeug $i$ (Fahrzeug $i+1$ fährt vor Fahrzeug $i$) |
| $g_i$ | Lücke vor Fahrzeug $i$: freie Zellen bis zum Fahrzeug davor |
| $v_{\max}$, $p$ | Höchstgeschwindigkeit, Wahrscheinlichkeit zu trödeln |
| $J$, $f_0$ | Fluss, Stau-Anteil |

**Regel 184** (Wolfram-Nummer; Zelle $c$ mit linkem Nachbarn $l$ und rechtem Nachbarn $r$, $c' = \text{Zustand der Zelle nach dem Schritt}$):
$$c' = \left\lfloor \frac{184}{2^{\,4l + 2c + r}} \right\rfloor \bmod 2 .$$

**Nagel-Schreckenberg**, ein paralleler Schritt in vier Teilschritten (für jedes Fahrzeug $i$, $\xi_i \in \{0,1\}$ mit $P(\xi_i = 1) = p$ unabhängig):
$$v_i \leftarrow \min(v_i + 1,\ v_{\max}), \qquad v_i \leftarrow \min(v_i,\ g_i), \qquad v_i \leftarrow v_i - \xi_i \cdot \mathbf{1}[v_i > 0], \qquad x_i \leftarrow x_i + v_i .$$

**Fluss ohne Zufallsbremsung** ($p = 0$; aufgezählt für $v_{\max} = 5$ und alle Starts mit $v = 0$ auf Ringen bis 10 Zellen, in der Simulation für größere Ringe gemessen):
$$J = \min\!\left(v_{\max}\,\rho,\ 1-\rho\right), \qquad J_{\max} = \frac{v_{\max}}{v_{\max}+1} \text{ bei } \rho = \frac{1}{v_{\max}+1}.$$

**Regel 184:** Einschwingzeit (größter Wert über alle $2^L$ Zustände, beobachtet für $L \le 14$, kein Beweis) und Fluss:
$$t^{*}(L,N) = \min(N,\, L-N) - 1, \qquad J = \min(\rho,\, 1-\rho).$$

**Stau bei $\rho > 1/2$ ohne Zufallsbremsung:** In jedem Schritt fahren höchstens $L-N$ Fahrzeuge (jedes braucht eine freie Zelle unmittelbar vor sich, verschiedene Fahrzeuge verschiedene Zellen), also stehen mindestens $2N-L$ von $N$:
$$f_0 \ge \frac{2N-L}{N}.$$

**Exakter Ring, $v_{\max} = 1$:** Zustand $s$ = Besetzungsmuster, $F(s)$ = Zahl der Fahrzeuge mit freier Zelle davor, $q = 1-p$. Jedes davon fährt unabhängig mit Wahrscheinlichkeit $q$. Die stationäre Verteilung $\pi$ löst
$$(P - I)\,\pi = 0, \quad \textstyle\sum_s \pi_s = 1, \qquad J = \frac{q}{L} \sum_s \pi_s\, F(s).$$

**Formel des unendlichen Rings** ($v_{\max}=1$, aus der Literatur, Zusammenfassung gelesen, nicht selbst bewiesen):
$$J(\rho, p) = \frac{1 - \sqrt{1 - 4\,q\,\rho\,(1-\rho)}}{2}, \qquad q = 1-p .$$

**Unsicherheit.** Standardfehler des Mittels über $R$ unabhängige Starts: $\mathrm{SE} = s/\sqrt{R}$ mit der Standardabweichung $s$ der Start-Mittel; „nicht unterscheidbar“ heißt $|J - J_{\max}| \le 2\sqrt{\mathrm{SE}^2 + \mathrm{SE}_{\max}^2}$.

**Literatur** (aus der Literatur, Zusammenfassung gelesen; Originale nicht gelesen, vor Veröffentlichung dort zu prüfen): Das Modell: Nagel und Schreckenberg, J. Phys. I France 2, 2221 (1992), nur die Fundstelle aus Sekundärquellen. Die Formel für $v_{\max}=1$: Schadschneider und Schreckenberg, „Cellular Automata for Traffic Flow: Analytical Results“, arXiv cond-mat/9511037, Zusammenfassung. Regel 184 und $\min(\rho, 1-\rho)$: Folgerung aus den Geschwindigkeitsangaben einer Übersichtsseite, hier selbst aufgezählt und gemessen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
