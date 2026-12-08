"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Komplexität am Regler-Maximum (Elemente = Starts x Fahrzeuge, Schritte): Hauptansicht L = 400, N <= 399, 2000 Schritte vorab + 500 Mittelung, 20 Starts: etwa 4 x 10^7 Element-Schritte
(unter 2 s); Experiment 1: 200 Starts, L <= 200, 3 L Schritte; Experiment 3: L = 600, 40 Starts, bis 5000 + 3000 Schritte; Experiment 6: exakter Ring, 2^L-nahe Zustandszahl
(L = 14: 3432 Zustände). Alles über etwa 10 s steht eingefroren in `data/` (`nsr_tabellen.py`)."""

# --- Hauptansicht ------------------------------------------------------------------------------------------------------------------------------
L_MIN, L_MAX, DEFAULT_L = 20, 400, 100
N_MIN, N_MAX, DEFAULT_N = 1, L_MAX - 1, 15                 # N <= L - 1; die App begrenzt N auf L - 1
VMAX_MIN, VMAX_MAX, DEFAULT_VMAX = 1, 5, 5
P_MIN, P_MAX, DEFAULT_P = 0.0, 0.5, 0.3
P_STEP = 0.05
STARTS = ("gleichmaessig", "zufall", "block")
START_NAMEN = {
    "gleichmaessig": "gleichmäßig verteilt, v = v_max",
    "zufall": "zufällige Plätze, v = 0",
    "block": "ein Block hintereinander, v = 0",
}
DEFAULT_START = "gleichmaessig"
VORAB_MIN, VORAB_MAX, DEFAULT_VORAB, VORAB_STEP = 0, 2000, 0, 100
SEED_MAX, DEFAULT_SEED = 999999, 35
T_BILD = 120                               # Zeilen (Schritte) des Raum-Zeit-Bildes
MITTEL_STARTS, MITTEL_SCHRITTE = 20, 500   # Mittelung über unabhängige Starts nach dem Einschwingen

# --- Experiment 1: Regel 184 --------------------------------------------------------------------------------------------------------------------
E1_L_MIN, E1_L_MAX, E1_DEFAULT_L = 12, 200, 24
E1_STARTS = 200                            # Zufallsstarts (für L > 14)
E1_ENUM_MAX = 14                           # Aufzählung aller 2^L Zustände bis hier (eingefroren)
E1_FORMEN = ("block", "abwechselnd", "zufall")
E1_NAMEN = {"block": "ein Block", "abwechselnd": "gleichmäßig verteilt", "zufall": "zufällig"}

# --- Experiment 2: Fundamentaldiagramm ----------------------------------------------------------------------------------------------------------
E2_LS = (400, 1200)
E2_RASTER = (0.05, 0.02, 0.01)
E2_LIVE_STARTS, E2_LIVE_T0, E2_LIVE_T1 = 16, 3000, 1500
E2_LIVE_BASIS = 7101

# --- Experiment 3: Stau aus dem Nichts? ----------------------------------------------------------------------------------------------------------
E3_L, E3_STARTS, E3_GRENZE = 600, 40, 5000
E3_T0, E3_T1 = 2000, 1000
E3_RHO_MAX = 0.9
E3_BASIS = 7102

# --- Experiment 4: Wie groß muss der Ring sein? -------------------------------------------------------------------------------------------------
E4_LIVE_MAX_L = 800
E4_LIVE_STARTS, E4_LIVE_T0, E4_LIVE_T1 = 40, 6000, 3000
E4_BASIS = 7103

# --- Experiment 5: Stationär? -----------------------------------------------------------------------------------------------------------------------
E5_LIVE_MAX_L, E5_LIVE_STARTS, E5_LIVE_FENSTER, E5_BREITE = 400, 20, 8, 1000
E5_BASIS = 7104

# --- Experiment 6: exakter Ring -----------------------------------------------------------------------------------------------------------------
E6_L_MIN, E6_L_MAX, E6_DEFAULT_L = 6, 14, 10
E6_P_MIN, E6_P_MAX, E6_P_STEP, E6_DEFAULT_P = 0.05, 0.95, 0.05, 0.5
E6_SIM_STARTS, E6_SIM_T0, E6_SIM_T1 = 200, 500, 2000
E6_BASIS = 7105

# --- Farben ------------------------------------------------------------------------------------------------------------------------------------------
COLOR_FREI = "#f1f1f1"
COLOR_STEHT = "#b2182b"
COLOR_LINE = "#2F6B65"
COLOR_LINE2 = "#4c78a8"
COLOR_FORMEL = "#7f7f7f"

PRESETS = {
    "Stau durch Zufallsbremsung (p = 0,3)": {"l": DEFAULT_L, "n": DEFAULT_N, "vmax": DEFAULT_VMAX, "p": DEFAULT_P, "start": DEFAULT_START, "vorab": DEFAULT_VORAB, "seed": DEFAULT_SEED},
    "Regel 184: Anfahrwelle": {"l": 60, "n": 15, "vmax": 1, "p": 0.0, "start": "block", "vorab": 0, "seed": DEFAULT_SEED},
    "Freier Verkehr (p = 0, ρ = 0,1)": {"l": 100, "n": 10, "vmax": 5, "p": 0.0, "start": "gleichmaessig", "vorab": 0, "seed": DEFAULT_SEED},
    "Maximum des Flusses (p = 0, ρ = 1/6)": {"l": 60, "n": 10, "vmax": 5, "p": 0.0, "start": "gleichmaessig", "vorab": 0, "seed": DEFAULT_SEED},
    "Anfangsstau bleibt (p = 0, zufälliger Start)": {"l": 200, "n": 60, "vmax": 5, "p": 0.0, "start": "zufall", "vorab": 500, "seed": DEFAULT_SEED},
    "Dichter Verkehr (ρ = 0,7, p = 0)": {"l": 100, "n": 70, "vmax": 5, "p": 0.0, "start": "gleichmaessig", "vorab": 200, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Regel 184: Anfahrwelle": "Regel 184 (v_max = 1, p = 0): 15 Fahrzeuge stehen als Block auf einem Ring mit 60 Zellen; die Anfahrwelle läuft nach hinten, ein Fahrzeug je Schritt.",
    "Freier Verkehr (p = 0, ρ = 0,1)": "Ohne Zufallsbremsung und bei geringer Dichte fährt jedes Fahrzeug mit v_max: kein Stau, der Fluss gleicht der Formel (Fall ohne Effekt der Zufallsbremsung).",
    "Maximum des Flusses (p = 0, ρ = 1/6)": "Ring mit 60 Zellen und 10 Fahrzeugen (ρ = 1/6): bei p = 0 und v_max = 5 der größte Fluss, 5/6 Fahrzeuge je Zelle und Schritt; auf dem Raster 0,05 läge das Maximum bei 0,20 mit 0,8.",
    "Stau durch Zufallsbremsung (p = 0,3)": "Gleichmäßiger Start bei ρ = 0,15 und Trödeln mit p = 0,3: einzelne Bremsungen laufen als Wellen nach hinten, Fahrzeuge halten an.",
    "Anfangsstau bleibt (p = 0, zufälliger Start)": "Zufälliger Start bei ρ = 0,3 ohne Trödeln: zufällig nebeneinander stehende Fahrzeuge bleiben als Stau erhalten; ein gleichmäßiger Start hält bei ρ ≤ 0,5 nie an.",
    "Dichter Verkehr (ρ = 0,7, p = 0)": "Bei ρ > 0,5 stehen auch ohne Trödeln und aus gleichmäßigem Start mindestens (2N − L) von N Fahrzeugen in jedem Schritt (Zählgrund: höchstens L − N Fahrzeuge finden eine freie Zelle).",
}
