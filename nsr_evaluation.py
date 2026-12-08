"""Kennzahlen und Verdikte (reine Funktionen: Zeilen und Zahlen hinein, (Art, Text) heraus; die App ruft `getattr(st, Art)(Text)`).

Jedes Verdikt nennt in seinem Satz die Voraussetzungen der Zahl (L, p, v_max, Raster, Zahl der Starts, Anfangszustand); Gegenfälle stehen im selben Satz. Die
Schwellen stehen als Konstanten oben und werden von `tests/test_verdicts.py` an handgesetzten Zeilen geprüft."""

import math

import numpy as np

from nsr_constants import START_NAMEN

SCHWELLE_LAENGE = 2.0          # Prozent: "innerhalb 2 %" gilt als L-unabhängig in dieser Zelle
SCHWELLE_Z = 3.0               # Standardfehler der Differenz: darüber gilt ein Unterschied als gesichert
EINSCHWING_SE = 3.0            # Einschwingband: innerhalb 3 Standardfehlern ...
EINSCHWING_ABS = 0.005         # ... oder 0,005 Fluss
TOL = 1e-9


def de(x: float, stellen: int = 3) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float, stellen: int = 1) -> str:
    return f"{x:+.{stellen}f}".replace(".", ",") + " %"


# --- Kennzahlen -------------------------------------------------------------------------------------------------------------------------------

def fluss_formel_p0(rho: float, vmax: int) -> float:
    """Fluss ohne Zufallsbremsung (p = 0): min(v_max rho, 1 - rho) Fahrzeuge je Zelle und Schritt."""
    return min(vmax * rho, 1.0 - rho)


def stau_untergrenze(N: int, L: int) -> float:
    """Zählgrund (p = 0, N > L/2): je Schritt fahren höchstens L - N Fahrzeuge, also stehen mindestens 2N - L von N; sonst 0."""
    return max(0.0, (2 * N - L) / N) if N > 0 else 0.0


def ist_echte_rasterdichte(rho: float) -> bool:
    """Dichte auf dem Hundertstel-Raster (schließt die Zusatzzelle rho = 1/6 aus)."""
    return abs(rho * 100 - round(rho * 100)) < 1e-6


def raster_teilmenge(zeilen: list, raster: float) -> list:
    """Zeilen (dicts mit rho) auf dem Raster `raster` (0,05 / 0,02 / 0,01), ohne Zusatzzelle 1/6."""
    schritt = int(round(raster * 100))
    return [z for z in zeilen if ist_echte_rasterdichte(z["rho"]) and int(round(z["rho"] * 100)) % schritt == 0]


def maximum(zeilen: list) -> dict:
    """Zeile mit dem größten J (bei Gleichstand die kleinere Dichte)."""
    return max(zeilen, key=lambda z: (z["J"], -z["rho"]))


def nicht_unterscheidbar(zeilen: list, faktor: float = 2.0) -> list:
    """Dichten, deren J vom Maximum nicht zu unterscheiden ist: |J - J_max| <= faktor * sqrt(SE^2 + SE_max^2)."""
    m = maximum(zeilen)
    return [z["rho"] for z in zeilen if abs(z["J"] - m["J"]) <= faktor * math.hypot(z["J_se"], m["J_se"])]


def staudichte(zeilen: list, schwelle: float):
    """Kleinste Dichte der Zeilen mit f0 >= schwelle (Stau-Kriterium: Zeitmittel des Anteils stehender Fahrzeuge), sonst None."""
    treffer = [z["rho"] for z in zeilen if z["f0"] >= schwelle]
    return min(treffer) if treffer else None


def z_wert(a: float, se_a: float, b: float, se_b: float) -> float:
    s = math.hypot(se_a, se_b)
    return (a - b) / s if s > 0 else (0.0 if a == b else math.inf)


def erstes_fenster_im_band(fenster: list) -> int | None:
    """Index des ersten Fensters, dessen J innerhalb 3 Standardfehlern oder 0,005 des Mittels der letzten vier Fenster liegt (0-gezählt), sonst None."""
    letzte = float(np.mean([f[0] for f in fenster[-4:]]))
    for i, f in enumerate(fenster):
        if abs(f[0] - letzte) <= max(EINSCHWING_SE * f[1], EINSCHWING_ABS):
            return i
    return None


# --- Verdikte -----------------------------------------------------------------------------------------------------------------------------------

def verdict_ring(L, N, vmax, p, start_name, J_bild, J_mittel, J_se, f0_mittel, q_mittel, starts, schritte, vorab):
    """Hauptansicht: gemessener Fluss gegen den Vergleichswert bei p = 0; bei p > 0 gibt es für v_max > 1 keine geschlossene Formel."""
    rho = N / L
    kopf = (f"Ring mit L = {L} Zellen, N = {N} Fahrzeugen (ρ = {de(rho)}), v_max = {vmax}, p = {de(p, 2)}, Start: {start_name}; Mittel über {starts} Starts, "
            f"{schritte} Schritte nach {vorab} Einschwingschritten: Fluss J = {de(J_mittel, 4)} ± {de(J_se, 4)}, Stau-Anteil f0 = {de(f0_mittel)}, mittlere längste Staulänge {de(q_mittel, 1)}.")
    if p == 0:
        f = fluss_formel_p0(rho, vmax)
        diff = J_mittel - f
        if abs(diff) <= 0.01:
            return "success", kopf + f" Vergleichswert ohne Zufallsbremsung min(v_max ρ, 1 − ρ) = {de(f, 4)} (aufgezählt für v_max = 5 und Starts mit v = 0 auf Ringen bis 10 Zellen, sonst gemessen); Abstand {de(diff, 4)}."
        return "warning", kopf + (f" Vergleichswert min(v_max ρ, 1 − ρ) = {de(f, 4)}, Abstand {de(diff, 4)}: der Ring ist nach {vorab} Einschwingschritten noch nicht stationär "
                                  "(Block- oder Anfangsstau lösen sich bei p = 0 langsam auf).")
    return "info", kopf + " Mit p > 0 und v_max > 1 gibt es keine geschlossene Formel; Vergleichswerte stehen in den Experimenten 2 bis 6."


def verdict_regel184(L, N, t_ein, m, groesst, formel, quelle, starts):
    """Experiment 1. `quelle`: "aufzaehlung" (alle 2^L Zustände, L <= 14) oder "zufall" (größter Wert über `starts` Zufallsstarts)."""
    if N <= 0 or N >= L:
        return "info", f"N = {N} bei L = {L}: kein Fahrzeug kann fahren (leerer oder ganz voller Ring), es gibt keine Einschwingzeit."
    ab = f"Ab Schritt {t_ein} fahren genau {m} von {N} Fahrzeugen je Schritt (L = {L})"
    if quelle == "aufzaehlung":
        gleich = groesst == formel
        text = f"{ab}; längste Einschwingzeit aller 2^{L} = {2 ** L} Zustände mit {N} Fahrzeugen: {groesst} (Formel min(N, L − N) − 1 = {formel}, beobachtet, kein Beweis)."
        return ("success" if gleich else "warning"), text
    text = f"{ab}; größter Wert der Einschwingzeit über {starts} Zufallsstarts mit {N} Fahrzeugen: {groesst} (Formel min(N, L − N) − 1 = {formel}, aus der Aufzählung bis L = 14 übertragen)."
    if groesst > formel:
        return "warning", text + " Der Zufallsstart liegt über der Formel: die Übertragung auf diesen Ring gilt nicht."
    return "success", text


def verdict_fundamental(L, p, vmax, raster, zeilen, zeilen05, frozen_L1200=None, nu_bereich=None):
    """Experiment 2. `zeilen`: Messzeilen auf dem gewählten Raster; `zeilen05`: dieselben Messungen auf dem Raster 0,05; `frozen_L1200`: (rho, J) des eingefrorenen Maximums bei L = 1200."""
    m = maximum(zeilen)
    m5 = maximum(zeilen05)
    text = (f"L = {L}, p = {de(p, 2)}, v_max = {vmax}, Raster {de(raster, 2)}: Maximum J = {de(m['J'], 4)} bei ρ = {de(m['rho'], 3)} "
            f"(Lage ± {de(raster / 2, 3)}); auf dem Raster 0,05 J = {de(m5['J'], 4)} bei ρ = {de(m5['rho'], 2)}.")
    if p == 0:
        text += f" Formel ohne Zufallsbremsung: Maximum {de(vmax / (vmax + 1), 4)} bei ρ = 1/{vmax + 1}."
    if nu_bereich:
        text += f" Von der Lage nicht unterscheidbare Dichten (Abstand höchstens 2 Standardfehler der Differenz): {de(min(nu_bereich), 3)} bis {de(max(nu_bereich), 3)}."
    if frozen_L1200:
        rho_e, J_e = frozen_L1200
        text += f" Eingefroren bei L = 1200 (Raster 0,01): {de(J_e, 4)} bei ρ = {de(rho_e, 2)}; das Maximum bei L = {L} liegt {prozent(100 * (m['J'] / J_e - 1))} gegen diesen Wert."
    return "info", text


def verdict_stau(start, L, N, p, R, grenze, angehalten, median_halt, f0, f0_max_start, q, T0, T1):
    """Experiment 3: Stau aus dem Nichts? Alle Zahlen aus `R` Starts auf dem Ring mit L Zellen; `start` in {"gleichmaessig", "zufall"};
    "angehalten" = Zahl der Starts, in denen bis `grenze` Schritte ein Fahrzeug stand."""
    rho = N / L
    kopf = f"L = {L}, N = {N} (ρ = {de(rho, 2)}), p = {de(p, 2)}, Start: {START_NAMEN[start]}, {R} Starts"
    if p == 0:
        gleichmaessig = start == "gleichmaessig"
        schranke = stau_untergrenze(N, L)
        if gleichmaessig and 2 * N <= L:
            if f0_max_start <= TOL:
                return "success", f"{kopf}: kein Fahrzeug hält an (f0 = 0 in allen {R} Starts, Schritte {T0} bis {T0 + T1}); ohne Zufallsbremsung entsteht aus gleichmäßigem Start bei ρ ≤ 0,5 kein Stau."
            return "warning", f"{kopf}: f0 = {de(f0)} > 0: unerwartet, die Aussage „gleichmäßiger Start bei ρ ≤ 0,5 hält nie an“ gilt hier nicht."
        if 2 * N > L:
            ok = f0 >= schranke - 1e-9
            return ("success" if ok else "warning"), (f"{kopf}: ρ > 0,5, es stehen {de(f0)} der Fahrzeuge (Zeitmittel), mindestens (2N − L)/N = {de(schranke)} "
                                                         f"(je Schritt fahren höchstens L − N Fahrzeuge); das Stehen hängt hier nicht am Zufall.")
        if f0 > TOL:
            return "info", f"{kopf}: der Anfangsstau bleibt, Stau-Anteil f0 = {de(f0)} nach {T0} Schritten Einschwingen (Mittel über Schritte {T0} bis {T0 + T1}); ohne Zufallsbremsung löst er sich nicht auf."
        return "info", f"{kopf}: f0 = 0, bei dieser Dichte bleibt aus dem zufälligen Start kein Anfangsstau zurück (in {R} Starts, Schritte {T0} bis {T0 + T1})."
    halt = (f"in {angehalten} von {R} Starts stand bis zur Grenze von {grenze} Schritten ein Fahrzeug" if angehalten < R else f"in allen {R} Starts stand bis zur Grenze von {grenze} Schritten ein Fahrzeug")
    med = f", Median der Zeit bis zum ersten Halt {de(median_halt, 0)} Schritte" if angehalten and median_halt is not None else ""
    nicht = " (Starts ohne Halt: „nicht angehalten bis zur Grenze“, nicht „hält nie an“)" if angehalten < R else ""
    return "info", f"{kopf}: {halt}{med}{nicht}; Stau-Anteil f0 = {de(f0)}, mittlere längste Staulänge {de(q, 1)} (Schritte {T0} bis {T0 + T1})."


def verdict_laenge(L, p, rho, J_L, J_ref, q_L, q_ref, L_ref=3200):
    """Experiment 4: Fluss bei Ringlänge L gegen den Wert bei L = 3200 (gleiche Zelle) und die längste Staulänge."""
    x = 100 * (J_L / J_ref - 1)
    innen = abs(x) <= SCHWELLE_LAENGE
    text = (f"p = {de(p, 2)}, ρ = {de(rho, 2)}, v_max = 5: Der Fluss liegt bei L = {L} um {prozent(x)} gegen den Wert bei L = {L_ref} (innerhalb {de(SCHWELLE_LAENGE, 0)} %: {'ja' if innen else 'nein'}); "
            f"die mittlere längste Staulänge wächst von {de(q_L, 1)} auf {de(q_ref, 1)} Fahrzeuge (Maximum über mehr Staus: mit L wächst auch die Zahl der Staus).")
    return ("success" if innen else "warning"), text


def verdict_einschwing(L, p, rho, kind_a, kind_b, a, a_se, b, b_se, erstes_a, erstes_b, breite, p0_f0=None):
    """Experiment 5: Fluss im letzten Fenster (zufälliger gegen gleichmäßigen Start) und erstes Fenster im Band. `p0_f0` = (f0 zufällig, f0 gleichmäßig) bei p = 0."""
    z = z_wert(a, a_se, b, b_se)
    kein = abs(z) <= SCHWELLE_Z
    satz = (f"L = {L}, p = {de(p, 2)}, ρ = {de(rho, 2)}: Fluss im letzten Fenster ({breite} Schritte) {de(a, 4)} ({kind_a}) gegen {de(b, 4)} ({kind_b}), z = {de(z, 1)}: "
            f"{'kein Unterschied nachweisbar' if kein else 'Unterschied'} (Grenze {de(SCHWELLE_Z, 0)} Standardfehler der Differenz).")
    def fenster_text(e):
        return "kein Fenster im Band" if e is None else f"Fenster {e + 1}"
    satz += f" Erstes Fenster im Band ({kind_a} / {kind_b}): {fenster_text(erstes_a)} / {fenster_text(erstes_b)}."
    if p0_f0 is not None:
        satz += f" Stau-Anteil bei p = 0 im letzten Fenster: {de(p0_f0[0])} ({kind_a}) gegen {de(p0_f0[1])} ({kind_b}); der Anfangszustand entscheidet über den Stau, nicht über den Fluss."
    return ("info" if kein else "warning"), satz


def verdict_exakt(L, N, p, J_exakt, J_formel, J_sim, J_sim_se, zustaende):
    """Experiment 6: exakter Fluss auf dem Ring (v_max = 1) gegen die Formel des unendlichen Rings und die Simulation."""
    rho = N / L
    d = J_exakt - J_formel
    richtung = "über" if d > 0 else "unter"
    z = z_wert(J_sim, J_sim_se, J_exakt, 0.0)
    return "info", (f"L = {L}, N = {N} (ρ = {de(rho, 3)}), p = {de(p, 2)}, v_max = 1: exakt J = {de(J_exakt, 5)} ({zustaende} Zustände), Formel des unendlichen Rings {de(J_formel, 5)}, "
                    f"Abstand {de(d, 5)} (exakter Wert {richtung} der Formel): Endlichkeitseffekt auch im exakten Fall. Simulation {de(J_sim, 5)} ± {de(J_sim_se, 5)} (z = {de(z, 1)} gegen exakt).")
