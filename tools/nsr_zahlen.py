"""Druckt die Messzahlen der eingefrorenen Tabellen, die in README und Tests stehen (Quelle für `tests/test_claims.py`).

    python tools/nsr_zahlen.py          Ausgabe auf stdout

Alle Zahlen kommen aus `data/nsr_*.json` (erzeugt von `tools/nsr_make_tables.py`); nichts wird neu gerechnet."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nsr_evaluation as EV  # noqa: E402
import nsr_tabellen as T  # noqa: E402


def de(x, n=4):
    return f"{x:.{n}f}"


def main():
    print("== B3: Fundamentaldiagramm, L = 1200, Raster 0,01 (ohne 1/6), 60 Starts")
    for p in T.FEIN_PS:
        zeilen = {s: EV.raster_teilmenge(T.fein_zeilen(s, p), 0.01) for s in "AB"}
        ma, mb = EV.maximum(zeilen["A"]), EV.maximum(zeilen["B"])
        z5a = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p), 0.05))
        z02a = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p), 0.02))
        mix = max(T.fein_zeilen("A", p), key=lambda z: z["J"])
        line = (f"p {p}: A J_max {de(ma['J'])} bei {ma['rho']:.2f} (SE {ma['J_se']:.4f}) | B J_max {de(mb['J'])} bei {mb['rho']:.2f} | Raster 0,05: {de(z5a['J'])} bei {z5a['rho']:.2f}"
                f" | Raster 0,02: {de(z02a['J'])} bei {z02a['rho']:.2f} | mit 1/6: {de(mix['J'])} bei {mix['rho']:.4f}")
        if p > 0:
            l4 = EV.maximum(EV.raster_teilmenge(T.fein_zeilen("A", p, 400), 0.01))
            line += f" | L=400: {de(l4['J'])} bei {l4['rho']:.2f} ({100 * (l4['J'] / ma['J'] - 1):+.1f} %)"
        print(line)
    print("== Lage auf dem Raster 0,005 (fein005), nicht unterscheidbar")
    t = T.lade("fein005")
    for p in T.FEIN005_PS:
        z = sorted((t[k] for k in t if k[0] == p), key=lambda r: r["rho"])
        m = EV.maximum(z)
        nu = EV.nicht_unterscheidbar(z)
        print(f"p {p}: Maximum {de(m['J'])} bei {m['rho']:.4f}; nicht unterscheidbar {min(nu):.4f} bis {max(nu):.4f}; Dichten {[round(r['rho'], 4) for r in z]}")
    print("== B6: Staudichte je Schwelle (kleinste Dichte auf dem Raster 0,01 mit f0 >= Schwelle), Menge A | B")
    for p in T.FEIN_PS:
        for s in "AB":
            zz = EV.raster_teilmenge(T.fein_zeilen(s, p), 0.01)
            print(f"p {p} {s}:", {sw: EV.staudichte(zz, sw) for sw in (0.02, 0.05, 0.10)})
    print("== freier Ast: J/rho bei rho = 0,04, L = 1200, Menge A")
    for p in T.FEIN_PS:
        z = next(z for z in T.fein_zeilen("A", p) if abs(z["rho"] - 0.04) < 1e-9)
        print(f"p {p}: J/rho = {z['J'] / z['rho']:.3f} (v_max - p = {5 - p:.2f})")
    print("== B4: Ringlänge, Abstand von J zum Wert bei L = 3200 (%), Menge A | B; q")
    for (p, rho) in T.LAENGE_ZELLEN:
        for s in "AB":
            zz = T.laenge_zeilen(s, p, rho)
            ref = zz[-1]
            print(f"p {p} rho {rho} {s}: ", " ".join(f"L{z['L']}:{100 * (z['J'] / ref['J'] - 1):+.1f}%/q{z['q']:.1f}/f0{z['f0']:.3f}" for z in zz), f"| J(3200) {ref['J']:.4f}")
    print("== B5: Einschwingen und Anfangszustand (12 Fenster, 40 Starts)")
    for (L, p, rho) in T.START_ZELLEN:
        fz, fg = T.start_fenster("zufall", L, p, rho), T.start_fenster("gleichmaessig", L, p, rho)
        z = EV.z_wert(fz[-1][0], fz[-1][1], fg[-1][0], fg[-1][1])
        print(f"L {L} p {p} rho {rho}: letztes Fenster J {fz[-1][0]:.4f} (zufällig) gegen {fg[-1][0]:.4f} (gleichmäßig), z = {z:+.2f}; erstes Fenster im Band: {EV.erstes_fenster_im_band(fz)} / {EV.erstes_fenster_im_band(fg)}; f0 erstes Fenster {fz[0][2]:.3f} / {fg[0][2]:.3f}")
    print("== B7: p = 0, L = 1000, f0 je Fenster, Menge A | B")
    for r in T.P0_RHOS:
        s = f"rho {r:.2f} N {int(round(r * 1000))}: "
        for kind in T.START_KINDER:
            for satz in "AB":
                fen = T.p0_fenster(satz, r, kind)
                s += f"{kind[:4]} {satz}: f0 {fen[-1][2]:.3f} (J {fen[-1][0]:.4f}) | "
        s += f"Untergrenze {EV.stau_untergrenze(int(round(r * 1000)), 1000):.3f}, Formel J {min(5 * r, 1 - r):.4f}"
        print(s)
    print("== B8: v_max = 1, Simulation gegen Formel des unendlichen Rings")
    t = T.lade("vmax1")
    for L in T.VMAX1_LS:
        for p in T.VMAX1_PS:
            d = max(abs(t[(L, p, k)]["J"] - t[(L, p, k)]["formel"]) for k in range(1, 10))
            print(f"L {L} p {p}: größter Abstand {d:.4f}")
    print("== exakter Ring (rho = 1/2, p = 1/2, v_max = 1)")
    t = T.lade("exakt")
    for L in T.EXAKT_LS:
        print(f"L {L}: J {t[(L,)]['J']:.5f} ({t[(L,)]['zustaende']} Zustände, Rest {t[(L,)]['rest']:.1e}), Formel {t[(L,)]['formel']:.5f}")
    print("== Regel 184: Aufzählung")
    t = T.lade("regel184")
    print("Fälle:", sum(len(v["einschwing"]) for v in t.values()), "alle gleich min(N, L-N)-1:", all(v["einschwing"][str(n)] == min(n, L - n) - 1 for (L,), v in t.items() for n in range(1, L)))
    print("GESAMT: Tabellen gelesen")
    _ = math


if __name__ == "__main__":
    main()
