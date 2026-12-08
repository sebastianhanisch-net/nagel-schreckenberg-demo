"""Plotly-Abbildungen (alle Achsen gesperrt, damit Touch-Scrollen nicht am Diagramm hängen bleibt). Gitter sind beschriftete Heatmaps mit Farbskala und Hover-Text, kein reiner Farbcode."""

import numpy as np
import plotly.graph_objects as go

import nsr_constants as C

_LAYOUT = dict(margin=dict(l=50, r=20, t=40, b=45), height=380, legend=dict(orientation="h", y=-0.22))


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _farben_v(vmax: int):
    """Farben je Geschwindigkeit 0..v_max: 0 rot (steht), dann von orange über gelb nach grün."""
    stufen = ["#b2182b", "#ef8a62", "#fddb7a", "#a6d96a", "#4daf4a", "#1a7a2e"]
    if vmax == 1:
        return [stufen[0], stufen[4]]
    return [stufen[min(5, round(i * 5 / vmax))] for i in range(vmax + 1)]


def _diskret(kategorien):
    """Diskrete Farbskala: Kategorie i (0-gezählt) belegt das Intervall [i/n, (i+1)/n]."""
    n = len(kategorien)
    skala = []
    for i, (_, farbe) in enumerate(kategorien):
        skala += [[i / n, farbe], [(i + 1) / n, farbe]]
    return skala


def raum_zeit(feld, kategorien, titel: str, xtitel: str = "Zelle"):
    """Raum-Zeit-Bild: Zeile t = Zustand nach t Schritten; `feld` enthält Kategorienummern (0 .. n-1); `kategorien` = [(Beschriftung, Farbe), ...]."""
    n = len(kategorien)
    z = np.asarray(feld)
    fig = go.Figure(go.Heatmap(
        z=z, zmin=-0.5, zmax=n - 0.5, colorscale=_diskret(kategorien), xgap=0, ygap=0,
        colorbar=dict(tickmode="array", tickvals=list(range(n)), ticktext=[k[0] for k in kategorien], len=0.9, thickness=14),
        hovertemplate="Zelle %{x}, Schritt %{y}: %{text}<extra></extra>",
        text=np.array([[kategorien[int(c)][0] for c in zeile] for zeile in z]) if z.size <= 30000 else None,
    ))
    fig.update_layout(title=titel, margin=dict(l=50, r=20, t=40, b=45), height=420)
    fig.update_yaxes(autorange="reversed", title="Schritt (nach unten)")
    fig.update_xaxes(title=xtitel)
    return _fest(fig)


def raum_zeit_nasch(feld_v, vmax: int, titel: str):
    """Raum-Zeit-Bild des Nagel-Schreckenberg-Modells: freie Zelle hellgrau, Fahrzeug nach Geschwindigkeit gefärbt (rot = steht)."""
    kategorien = [("frei", C.COLOR_FREI)] + [(f"v = {i}" + (" (steht)" if i == 0 else ""), f) for i, f in enumerate(_farben_v(vmax))]
    return raum_zeit(np.asarray(feld_v) + 1, kategorien, titel)


def raum_zeit_regel184(feld, titel: str):
    """Raum-Zeit-Bild der Regel 184: freie Zelle hellgrau, Fahrzeug dunkelgrün."""
    return raum_zeit(feld, [("frei", C.COLOR_FREI), ("Fahrzeug", "#1a5d57")], titel)


def fahrer_figur(fahrer, m: int, t_ein: int):
    """Zahl der fahrenden Fahrzeuge je Schritt gegen den stationären Wert min(N, L - N)."""
    t = np.arange(len(fahrer))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=fahrer, mode="lines+markers", line=dict(color=C.COLOR_LINE), marker=dict(size=4), name="fahrende Fahrzeuge je Schritt"))
    fig.add_hline(y=m, line=dict(color=C.COLOR_FORMEL, dash="dash"), annotation_text=f"min(N, L − N) = {m}", annotation_position="top right")
    fig.add_vline(x=t_ein, line=dict(color=C.COLOR_STEHT, dash="dot"), annotation_text=f"ab Schritt {t_ein}", annotation_position="bottom right")
    fig.update_layout(**_LAYOUT, title="Fahrende Fahrzeuge je Schritt")
    fig.update_xaxes(title="Schritt")
    fig.update_yaxes(title="Fahrzeuge", rangemode="tozero")
    return _fest(fig)


def fundamental_figur(serien, vmax: int, p: float, formel: bool, titel: str):
    """Fluss gegen Dichte. `serien` = [(Name, Zeilen, Farbe, Symbol)]; bei p = 0 die Formel min(v_max rho, 1 - rho) als Linie."""
    fig = go.Figure()
    if formel and p == 0:
        r = np.linspace(0, 0.32, 161)
        fig.add_trace(go.Scatter(x=r, y=np.minimum(vmax * r, 1 - r), mode="lines", line=dict(color=C.COLOR_FORMEL, dash="dash"), name="Formel min(v_max ρ, 1 − ρ)"))
    for name, zeilen, farbe, symbol in serien:
        fig.add_trace(go.Scatter(
            x=[z["rho"] for z in zeilen], y=[z["J"] for z in zeilen], mode="markers+lines", name=name, marker=dict(color=farbe, symbol=symbol, size=7),
            line=dict(color=farbe, width=1), error_y=dict(type="data", array=[z["J_se"] for z in zeilen], visible=True, thickness=1, width=2),
            hovertemplate="ρ = %{x:.3f}, J = %{y:.4f}<extra>" + name + "</extra>",
        ))
    fig.update_layout(**_LAYOUT, title=titel)
    fig.update_xaxes(title="Dichte ρ = N / L (Fahrzeuge je Zelle)", range=[0, 0.32])
    fig.update_yaxes(title="Fluss J (Fahrzeuge je Zelle und Schritt)", rangemode="tozero")
    return _fest(fig)


def laenge_figur(serien, L_gewaehlt: int | None, J_ref: float | None):
    """Fluss gegen Ringlänge (logarithmische Achse). `serien` = [(Name, [(L, J, J_se)], Farbe)]; Band ±2 % um den Wert bei L = 3200."""
    fig = go.Figure()
    if J_ref:
        fig.add_hrect(y0=J_ref * 0.98, y1=J_ref * 1.02, fillcolor="rgba(120,120,120,0.18)", line_width=0, annotation_text="±2 % um den Wert bei L = 3200", annotation_position="top left")
    for name, punkte, farbe in serien:
        fig.add_trace(go.Scatter(x=[a[0] for a in punkte], y=[a[1] for a in punkte], mode="markers+lines", name=name, marker=dict(color=farbe, size=7),
                                 error_y=dict(type="data", array=[a[2] for a in punkte], visible=True), hovertemplate="L = %{x}, J = %{y:.4f}<extra>" + name + "</extra>"))
    if L_gewaehlt:
        fig.add_vline(x=L_gewaehlt, line=dict(color=C.COLOR_STEHT, dash="dot"))
    fig.update_layout(**_LAYOUT, title="Fluss gegen Ringlänge")
    fig.update_xaxes(title="Ringlänge L (Zellen)", type="log")
    fig.update_yaxes(title="Fluss J")
    return _fest(fig)


def fenster_figur(serien, breite: int, titel: str, achse: str = "J"):
    """J (oder f0) je Fenster. `serien` = [(Name, [(J, J_se, f0)], Farbe)]."""
    fig = go.Figure()
    for name, fens, farbe in serien:
        x = list(range(1, len(fens) + 1))
        if achse == "J":
            fig.add_trace(go.Scatter(x=x, y=[f[0] for f in fens], mode="markers+lines", name=name, marker=dict(color=farbe, size=7),
                                     error_y=dict(type="data", array=[f[1] for f in fens], visible=True)))
        else:
            fig.add_trace(go.Scatter(x=x, y=[f[2] for f in fens], mode="markers+lines", name=name, marker=dict(color=farbe, size=7)))
    fig.update_layout(**_LAYOUT, title=titel)
    fig.update_xaxes(title=f"Fenster zu {breite} Schritten", dtick=1)
    fig.update_yaxes(title="Fluss J" if achse == "J" else "Stau-Anteil f0", rangemode="tozero")
    return _fest(fig)


def exakt_figur(punkte, formel: float):
    """Exakter Fluss auf dem Ring gegen L bei ρ = 1/2, p = 1/2, v_max = 1; Linie = Formel des unendlichen Rings. `punkte` = [(L, J)]."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[a[0] for a in punkte], y=[a[1] for a in punkte], mode="markers+lines", name="exakt (Markow-Kette)", marker=dict(color=C.COLOR_LINE, size=8)))
    fig.add_hline(y=formel, line=dict(color=C.COLOR_FORMEL, dash="dash"), annotation_text=f"Formel (1 − √p)/2 = {formel:.5f}".replace(".", ","), annotation_position="top right")
    fig.update_layout(**_LAYOUT, title="Exakter Fluss gegen Ringlänge (ρ = 1/2, p = 1/2, v_max = 1)")
    fig.update_xaxes(title="Ringlänge L (Zellen)", dtick=2)
    fig.update_yaxes(title="Fluss J")
    return _fest(fig)
