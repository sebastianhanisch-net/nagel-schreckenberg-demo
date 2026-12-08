# Zufallsbremsung im Zellraum – Regel 184 und Nagel-Schreckenberg (Streamlit-Demo)

**[→ Demo live ausprobieren](https://sebastianhanisch-nagel-schreckenberg-demo.streamlit.app/)**; das Repository gehört zu `github.com/sebastianhanisch-net/nagel-schreckenberg-demo`.

Stück 4 der Linie **zellularautomaten** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vehikel ist ein **Ring** aus Zellen mit
Fahrzeugen, die gleichzeitig (parallel) aktualisiert werden: **Regel 184** (ein Fahrzeug fährt eine Zelle, wenn die nächste frei ist) und das **Nagel-Schreckenberg-Modell** (NaSch: beschleunigen,
abbremsen auf die Lücke, mit Wahrscheinlichkeit p trödeln, fahren). Die Kante von Stück 2 („Alle 256 Regeln: wer breitet Störung aus?“) heißt: Regel 184 ist dort eine der 256 Regeln, hier mit Fluss und exakter
Wahrheit. Zu Stück 5 („Schwelle: Perkolation und Waldbrand“) besteht ein Kontrast: dort eine Schwelle, hier ein Fluss. Die Aufgabe: Fluss, Stau-Anteil und Einschwingzeit messen und zeigen,
**was davon am Raster, an der Ringlänge, am Anfangszustand und am Stau-Kriterium hängt**.

Alles ist ein Modell: keine Aussage über reale Straßen, keine Beratung. Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; die Prüfung läuft automatisiert (Tests unten) und durch Stichproben.

## Warum dieses Problem

Auf dem Ring ohne Ein- und Ausfahrten ist die Frage „Wann steht der Verkehr?“ erstaunlich schwer in einem Satz zu beantworten: Das Maximum des Flusses liegt auf einem groben Dichte-Raster an der falschen Stelle (p = 0: 0,20 statt 1/6),
kleine Ringe zeigen einen anderen Fluss als große, und was ein „Stau“ ist, hängt am Kriterium. Die Demo trennt die exakten Teile (Zählbeweise auf kleinen Ringen, exakte Markow-Kette) von den gemessenen
und sagt bei jeder Zahl, unter welchen Voraussetzungen sie gilt.

## Befunde und Korrekturen gegenüber dem Plan

Der Plan (`PLAN-04-verkehr.md`) enthielt Vormessungen mit dem Generator PCG64; im Bau ist alles mit SplitMix64 neu gemessen (meist zwei Zufalls-Seed-Mengen A und B, getrennt vom Abstimmen der Regler; Ausnahmen unter „Ehrliche Grenzen“).
Die Kernbotschaft hält; geändert haben sich diese Zahlen:

* **Ringlänge (Experiment 4):** Bei L = 800 liegt der Fluss in allen fünf Zellen und beiden Mengen innerhalb 1,5 % des Wertes bei L = 3200 (Plan: innerhalb 1,1 %); bei L = 400 bis zu 6,2 % (Plan: 5,8 %). Das Kriterium „innerhalb 2 %“ hält bei L = 800 weiterhin in allen zehn Reihen.
* **Staulänge je Verdopplung:** In der Zelle p = 0,5, ρ = 0,10 wächst die längste Staulänge in Menge A um 1,9 bis 2,1 je Verdopplung (Plan: 1,8 bis 2,0), in Menge B um 1,5 bis 2,1 (bei L = 3200 nur 24 Starts, daher mehr Streuung). In allen fünf Zellen und beiden Mengen wächst sie bei jeder Verdopplung von L = 400 bis 3200.
* **Anfangszustand und Fluss (Experiment 5):** Der größte Unterschied im letzten Fenster ist 1,64 Standardfehler (bei L = 100), nicht höchstens 1,4 Standardfehler wie in der Vormessung. Der Schluss (in 9 von 9 Zellen kein Unterschied nachweisbar) bleibt, die Grenze von 3 Standardfehlern wird nicht erreicht.
* **Staudichte nach Kriterium (Experiment 2):** Auf dem Raster 0,01 ohne die Zusatzdichte 1/6 liegt sie bei p = 0,05 bei 0,17 / 0,18 / 0,21 (Plan: 0,167 / 0,18 / 0,21) und bei p = 0,1 bei 0,15 / 0,17 / 0,19 (Plan: 0,16 / 0,167 / 0,19). Die Abweichung ist Rauschen am Schwellwert; die Aussage „hängt am Kriterium“ bleibt.
* **Formel für v_max = 1:** Der größte Abstand zwischen Simulation und Formel ist bei L = 200 0,0013 (Plan: 0,0011).
* **Aufzählung des Flusses ohne Zufallsbremsung:** Die Zyklusmittel-Probe für v_max = 5 läuft in den Tests bis L = 10 (der Plan nannte L ≤ 12).
* **Live-Zeiten:** Der Knopf in Experiment 2 steht bei L = 1200 nur auf den Rastern 0,02 und 0,05, bei L = 400 auch auf 0,01, damit ein Klick höchstens etwa 10 s rechnet.

## Modell

* **Ring** mit L Zellen und N Fahrzeugen, Dichte ρ = N/L, keine Ein- und Ausfahrten, **parallele** Aktualisierung (andere Reihenfolgen sind nicht gemessen).
* **Regel 184:** die Wolfram-Nummer 184 (Tabelle 111→1, 110→0, 101→1, 100→1, 011→1, 010→0, 001→0, 000→0) ist gleich der Fahrzeugbewegung; v_max = 1 und p = 0 in NaSch ist Regel 184.
* **NaSch:** je Schritt (1) v ← min(v+1, v_max), (2) v ← min(v, Lücke), (3) mit Wahrscheinlichkeit p v ← v − 1, nur wenn v > 0, (4) fahren. Die Formeln stehen im 📐-Expander der App.
* **Größen (überall gleich):** Fluss J = Σv/L je Schritt (Fahrzeuge je Zelle und Schritt); Stau-Anteil f0 = Anteil der Fahrzeuge mit v = 0 im Zeitmittel (nur „steht“ heißt „hält an“); Staulänge q = längste Folge hintereinander stehender Fahrzeuge,
  gemittelt über Momentaufnahmen. q ist ein Maximum über alle Staus des Rings. Standardfehler über unabhängige Starts.
* **Anfangszustände:** zufällige Plätze mit v = 0; gleichmäßig verteilt mit v = v_max; ein Block hintereinander mit v = 0 (nur zur Anschauung, nirgends verglichen).
* **Aus der Literatur, Zusammenfassung gelesen (Originale nicht gelesen):** NaSch (Nagel und Schreckenberg, J. Phys. I France 2, 2221, 1992; nur die Fundstelle aus Sekundärquellen) und die Formel J = (1 − √(1 − 4qρ(1−ρ)))/2 für v_max = 1 und den unendlichen Ring
  (q = 1 − p; Schadschneider und Schreckenberg, arXiv cond-mat/9511037). Beide werden hier nicht bewiesen; die Formel wird nur gemessen und gegen den exakten Ring gestellt. Für diese Demo wird nichts Neues behauptet.

## Methodik

* **Zufall:** SplitMix64, zählerbasiert und vektorisiert (die k-te Zahl ist die gleiche wie in der skalaren Vorlage); Zufalls-Seed je Zelle aus einer Kette von SplitMix-Schritten, nie `hash()`. Mittelwerte weichen auf verschiedenen Plattformen höchstens in der letzten Stelle ab.
* **Abstimmen und Messen sind getrennt:** Schwellen und Kriterien („Stau“ ab f0 ≥ 0,02 / 0,05 / 0,10, „L-unabhängig“ innerhalb 2 %, „kein Unterschied“ bis 3 Standardfehler) standen vor der Messung fest (Plan, Kopf von `nsr_evaluation.py`); die Vormessungen des Plans
  nutzten einen anderen Zufallsgenerator (PCG64). Zwei Zufalls-Seed-Mengen A und B bestätigen Lage und Größenordnung.
* **Zähleinheiten:** jede Aussage nennt L, p, v_max, Zahl der Starts, Anfangszustand und Raster; „Maximum“ immer mit Raster und Lage ± Raster/2; „L-unabhängig“ nur mit Toleranz (hier 2 %).
* **Exakte Teile:** Aufzählung aller 2^L Zustände der Regel 184 (L = 4 bis 14); Zyklusmittel des Flusses ohne Zufallsbremsung als Brüche; die stationäre Verteilung der Markow-Kette für v_max = 1 auf dem Ring (L = 8 bis 16, `scipy.sparse.linalg.spsolve`).
* **Live und eingefroren:** Was länger als etwa 10 s je Klick rechnet, steht vorgerechnet in `data/nsr_*.json` und wird von `tools/nsr_make_tables.py --check` an einer Stichprobe neu gerechnet; die Zahlen der README stehen in `tests/test_claims.py`.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: SplitMix64, die Tests lesen die eingefrorenen Tabellen und die Auswertungsfunktionen der App (`tests/test_claims.py`).

**Regel 184.** Aufgezählt über alle 2^L Zustände, L = 4 bis 14, 3 L Schritte: ab Schritt 2 L fahren genau min(N, L − N) Fahrzeuge je Schritt; die größte Einschwingzeit je (L, N) ist **min(N, L − N) − 1 in allen 88 Fällen**
(Beobachtung bis L = 14, kein Beweis). Im Block-Start fährt das Fahrzeug j (vorn = 0) im Schritt j zum ersten Mal.

**NaSch ohne Zufallsbremsung** (v_max = 5, Zyklusmittel aller Starts mit v = 0 auf Ringen bis 10 Zellen als Bruch): J = min(5N, L − N)/L. Das Maximum **5/6 liegt bei ρ = 1/6**; auf dem Raster 0,05 sähe man 0,8 bei 0,20 (Rastereffekt).
Simuliert (L = 1200, 60 Starts): 0,8333 bei ρ = 0,1667.

**Fundamentaldiagramm mit Zufallsbremsung** (v_max = 5, zufällige Plätze mit v = 0, L = 1200, ρ = 0,04 bis 0,30 in Schritten 0,01, 60 Starts je Zelle, 4000 Schritte Einschwingen, 2000 Messen; Zufalls-Seed-Mengen A und B):

| p | J_max (A / B) | ρ, Raster 0,01 (A = B) | ρ, Raster 0,005 (nicht unterscheidbar) | L = 400: J_max (gegen L = 1200) |
|---|---|---|---|---|
| 0 | 0,8333 / 0,8333 | 0,1667 (1/6) | exakt 1/6 | – |
| 0,05 | 0,7397 / 0,7395 | 0,16 | 0,155 bis 0,160 | 0,7486 (+1,2 %) |
| 0,10 | 0,6679 / 0,6687 | 0,15 | 0,145 bis 0,150 | 0,6795 (+1,7 %) |
| 0,20 | 0,5552 / 0,5553 | 0,13 | 0,125 bis 0,130 | 0,5696 (+2,6 %) |
| 0,30 | 0,4673 / 0,4684 | 0,11 | 0,105 bis 0,115 | 0,4868 (+4,2 %) |
| 0,40 | 0,3930 / 0,3942 | 0,09 | 0,090 | 0,4076 (+3,7 %) |
| 0,50 | 0,3257 / 0,3274 | 0,08 | 0,075 bis 0,080 | 0,3499 (+7,4 %) |

Das Maximum wandert auf dem Raster 0,01 von ρ = 0,16 (p = 0,05) auf 0,08 (p = 0,5), Lage ± 0,005, und sinkt von 0,739 auf 0,326 (L = 1200); bei L = 400 liegt es 1 bis 7 % höher. „Nicht unterscheidbar“ heißt: Abstand höchstens 2 Standardfehler der Differenz. Zeile p = 0: 0,1667 ist die Zusatzzelle ρ = 1/6 (N = 200), keine Dichte des Rasters 0,01; auf dem Raster 0,01 liegt das Maximum bei ρ = 0,17 mit J = 0,83.
Im freien Ast ist J/ρ ≈ v_max − p: bei ρ = 0,04 und p = 0,1 4,895, bei p = 0,5 4,486.

**Ringlänge (Abstand von J zum Wert bei L = 3200, v_max = 5; 100 Starts bei L ≤ 800, 40 bei L = 1600, 24 Starts bei L = 3200; 6000 Schritte Einschwingen, 3000 Messen; Menge A / Menge B):**

| p | ρ | L = 100 | L = 200 | L = 400 | L = 800 |
|---|---|---|---|---|---|
| 0,5 | 0,10 | +31,1 % / +31,2 % | +6,6 % / +7,5 % | +1,2 % / +1,4 % | +0,5 % / +0,8 % |
| 0,4 | 0,10 | +16,6 % / +16,3 % | +13,9 % / +13,4 % | +6,2 % / +5,9 % | +1,5 % / +1,3 % |
| 0,3 | 0,15 | +2,3 % / +2,4 % | +1,0 % / +0,9 % | +0,4 % / +0,7 % | +0,2 % / +0,2 % |
| 0,2 | 0,15 | +7,2 % / +7,6 % | +1,3 % / +1,4 % | +0,7 % / +0,8 % | +0,2 % / +0,3 % |
| 0,1 | 0,15 | +6,1 % / +6,2 % | +4,3 % / +4,3 % | +1,9 % / +2,0 % | +0,6 % / +0,7 % |

Bei L = 800 liegt J in allen fünf Zellen innerhalb 1,5 %, bei L = 400 bis 6,2 % (Zelle p = 0,4, ρ = 0,10). Der Stau-Anteil sättigt, die längste Staulänge nicht:

| p = 0,5, ρ = 0,10 | L = 400 | L = 800 | L = 1600 | L = 3200 |
|---|---|---|---|---|
| q (Menge A) | 4,2 | 6,3 | 8,2 | 10,2 |
| f0 (Menge A) | 0,165 | 0,179 | 0,186 | 0,190 |

f0 ändert sich von L = 800 auf L = 3200 in allen Zellen um höchstens 0,015; q wächst bei jeder Verdopplung. q ist das Maximum über alle Staus; mit L wächst deren Zahl, und ein Maximum über mehr Staus wächst auch bei (nahezu) gleicher Verteilung der Staugrößen (Erklärung, in der Demo nicht gemessen).

**Einschwingen und Anfangszustand** (v_max = 5, 12 Fenster zu 1000 Schritten, 40 Starts; zufällige Plätze mit v = 0 gegen gleichmäßig mit v = v_max; letztes Fenster; Block-Start nicht gemessen):

| L | p | ρ | J im letzten Fenster (zufällig / gleichmäßig) | z | erstes Fenster im Band (zufällig / gleichmäßig) |
|---|---|---|---|---|---|
| 1000 | 0,1 | 0,15 | 0,6688 / 0,6691 | -0,19 | 1 / 1 |
| 1000 | 0,1 | 0,12 | 0,5829 / 0,5829 | +0,37 | 1 / 1 |
| 1000 | 0,2 | 0,10 | 0,4753 / 0,4753 | -0,01 | 1 / 1 |
| 1000 | 0,3 | 0,10 | 0,4587 / 0,4597 | -1,40 | 2 / 1 |
| 1000 | 0,5 | 0,10 | 0,3208 / 0,3186 | +1,39 | 1 / 2 |
| 100 | 0,1 | 0,15 | 0,7076 / 0,7060 | +1,64 | 1 / 1 |
| 400 | 0,1 | 0,15 | 0,6790 / 0,6772 | +1,07 | 1 / 1 |
| 2000 | 0,1 | 0,15 | 0,6669 / 0,6684 | -1,35 | 2 / 2 |
| 1000 | 0,3 | 0,15 | 0,4552 / 0,4553 | -0,10 | 1 / 2 |

„Im Band“ heißt: J liegt innerhalb 3 Standardfehlern oder 0,005 um den Mittelwert der letzten vier Fenster. In **9 von 9 Zellen** ist im letzten Fenster kein Unterschied des Flusses nachweisbar (alle |z| unter 3, größtes 1,64; relative Differenz höchstens 0,7 %, Zelle L = 1000, p = 0,5, ρ = 0,10); ein kleinerer Unterschied lässt sich mit 40 Starts nicht ausschließen. Die Aussage gilt für diese Zellen und v_max = 5.

**Staudichte hängt am Kriterium** (kleinste Dichte auf dem Raster 0,01 ohne 1/6, L = 1200, zufälliger Start, mit f0 ≥ Schwelle; Menge A und B gleich):

| p | f0 ≥ 0,02 | f0 ≥ 0,05 | f0 ≥ 0,10 |
|---|---|---|---|
| 0,00 | 0,22 | 0,27 | nie bis 0,30 |
| 0,05 | 0,17 | 0,18 | 0,21 |
| 0,10 | 0,15 | 0,17 | 0,19 |
| 0,20 | 0,13 | 0,14 | 0,15 |
| 0,30 | 0,11 | 0,12 | 0,13 |
| 0,40 | 0,10 | 0,10 | 0,11 |
| 0,50 | 0,08 | 0,09 | 0,09 |

**Ohne Zufallsbremsung hängt der Stau-Anteil am Anfangszustand, der Fluss nicht** (p = 0, v_max = 5, L = 1000, 40 Starts, 5 Fenster zu 2000 Schritten, f0 im letzten Fenster; Mengen A / B; Untergrenze (2N − L)/N):

| ρ | zufälliger Start | gleichmäßiger Start | Untergrenze |
|---|---|---|---|
| 0,10 | 0,000 / 0,000 | 0,000 / 0,000 | 0,000 |
| 0,20 | 0,011 / 0,012 | 0,000 / 0,000 | 0,000 |
| 0,30 | 0,084 / 0,083 | 0,000 / 0,000 | 0,000 |
| 0,40 | 0,194 / 0,194 | 0,000 / 0,000 | 0,000 |
| 0,45 | 0,259 / 0,262 | 0,000 / 0,000 | 0,000 |
| 0,50 | 0,325 / 0,334 | 0,000 / 0,000 | 0,000 |
| 0,52 | 0,363 / 0,366 | 0,077 / 0,077 | 0,077 |
| 0,55 | 0,410 / 0,409 | 0,182 / 0,182 | 0,182 |
| 0,60 | 0,481 / 0,483 | 0,333 / 0,333 | 0,333 |
| 0,70 | 0,630 / 0,628 | 0,571 / 0,571 | 0,571 |
| 0,90 | 0,891 / 0,891 | 0,889 / 0,889 | 0,889 |

Aus gleichmäßigem Start hält bei p = 0 und ρ ≤ 0,5 kein Fahrzeug an; ein zufälliger Start behält bei ρ = 0,2 bis 0,5 einen Anfangsstau (bei ρ = 0,1 in diesen 40 Starts keinen), der ohne Zufallsbremsung bleibt. Bei ρ > 0,5 stehen auch aus gleichmäßigem Start
mindestens (2N − L)/N der Fahrzeuge (je Schritt fahren höchstens L − N Fahrzeuge); J = min(5ρ, 1 − ρ) gilt in beiden Anfangszuständen.

**Formel für v_max = 1** (L = 200 und 1000, p = 0,1 / 0,3 / 0,5, ρ = 0,1 bis 0,9, 40 Starts; aus der Literatur, Zusammenfassung gelesen, nicht bewiesen): der größte Abstand der Simulation zur Formel ist bei L = 1000 0,0002, bei L = 200 0,0013 (systematisch leicht darüber, Endlichkeitseffekt: der Abstand ist statistisch nicht null).

**Exakter Ring** (v_max = 1, ρ = 1/2, p = 1/2; stationäre Verteilung der Markow-Kette): der exakte Fluss liegt über dem Wert (1 − √p)/2 = 0,14645 der Formel des unendlichen Rings (Endlichkeitseffekt auch im exakten Fall) und nähert sich ihm mit L:

| L | Zustände | J exakt |
|---|---|---|
| 8 | 70 | 0,16406 |
| 10 | 252 | 0,16018 |
| 12 | 924 | 0,15770 |
| 14 | 3432 | 0,15598 |
| 16 | 12870 | 0,15472 |

## Ehrliche Grenzen

* **Nur ein Ring**, parallele Aktualisierung, eine Spur: Ein- und Ausfahrten, andere Reihenfolgen, Zweispurmodelle und Anfahrverzögerung (Slow-to-Start) sind andere Modelle und nicht gemessen.
* **v_max** ist in den eingefrorenen Messungen 5; für v_max = 1 gibt es die exakte Rechnung und die Formel, andere Werte nur live in Experiment 2.
* **Zufalls-Seed-Mengen:** zwei beim Fundamentaldiagramm bei L = 1200, bei der Ringlänge, bei der Staudichte und bei der Tabelle für p = 0; nur eine bei L = 400, beim Raster 0,005, bei der Tabelle zum Anfangszustand und bei v_max = 1; die Lage des Maximums ist nur auf ± Raster/2 ausgewiesen.
* **Einschwingzeit am Maximum** bei p ≤ 0,05 ist nicht gesondert geprüft; der Block-Start ist nicht verglichen.
* **Zähleinheit der Staulänge:** q ist ein Maximum über alle Staus; der Vergleich über L sagt nichts über die Staugröße eines einzelnen Staus.
* **Absolutaussagen** („hält nie an“, „Einschwingzeit höchstens min(N, L − N) − 1“) gelten für die gezählten Fälle (Aufzählung bis L = 14, Zählgrund für N > L/2), nicht als Beweis für alle L.
* **Zeit und Zellen haben keine Einheiten:** die Ergebnisse sagen nichts über reale Straßen, Geschwindigkeiten oder Staus. Das Modell wird in der Literatur mit Zellenlänge und Schrittdauer verknüpft; das ist Konvention der Autoren, hier weder geprüft noch behauptet.
* **Negativbefund:** Für p > 0 war in keiner der neun Zellen ein Einfluss des Anfangszustands auf J im letzten Fenster nachweisbar (relative Differenz höchstens 0,7 %, |z| ≤ 1,64); über diese Zellen und v_max = 5 hinaus ist nichts gemessen.

## Tests

**212 Tests**, Laufzeit rund 70 Sekunden auf einem Kern (einmal gemessen, 2026-12-08). Gezählt wird mit `pytest tests/ --collect-only`.

* **Zähl- und Handwerte, Orakel gegen die Definition:** `tests/test_regel184.py` (19 Tests): Tabelle aus der Wolfram-Nummer, alle Ringe L = 3 bis 12 gegen die Fahrzeugbewegung, Aufzählung L = 4 bis 14 gegen die Formel und eine zweite Schleife über Zellen (L ≤ 9), Block-Anfahrwelle, Randfälle;
  `tests/test_nasch.py` (16 Tests): Handrechnungen (Bremswelle, Stau aus dem Nichts), Listen-Schleife als Orakel für 200 Zustände, Eigenschaften (keine Kollision, Reihenfolge und Zahl erhalten), Randfälle (N = 1, L − 1, L, p = 1), Zyklusmittel als Brüche, Gegenproben der Absolutaussagen;
  `tests/test_oracle_nagel_schreckenberg.py` (21 Tests): Übergangsmatrix gegen die Aufzählung aller Bremsmuster, Handwert 3/16, v_max = 2 exakt gegen Simulation, freier Ast, Formelbänder.
* **Messung und Verdikte:** `tests/test_messung.py` (8 Tests): Staulänge, Standardfehler, Fluss und Stau-Anteil von Hand, erster Halt, Fenster, Wiederholbarkeit; `tests/test_verdicts.py` (15 Tests): jedes Verdikt und jede Schwelle an handgesetzten Zeilen, auch an den Rändern.
* **Zahlen der README:** `tests/test_claims.py` (23 Tests) rechnet jede Tabellenzeile und jede Aussage der README aus den eingefrorenen Tabellen nach; `tests/test_tabellen.py` (24 Tests): Schlüssel gleich Vorschrift, gültiges JSON mit LF, Stichprobe neu gerechnet, Wertebereiche.
* **Experimente, Presets, Oberfläche:** `tests/test_experimente.py` (22 Tests), `tests/test_presets.py` (17 Tests: jedes Preset zeigt, was sein Name sagt), `tests/test_app.py` (7 Tests: Rauchtest, Live-Knöpfe, Auswahlfelder an den Enden), `tests/test_layout.py` (17 Tests),
  `tests/test_footer.py` (2 Tests), `tests/test_runtime_imports.py` (1 Test), `tests/test_modul_frisch.py` (15 Tests), `tests/test_rng.py` (5 Tests: SplitMix64 gegen Referenzwerte und die skalare Vorlage).

Zufallszahlen laufen nur als Band; es gibt keine Laufzeit-Tests. Nicht getestet: das Verhalten auf Streamlit Cloud (deployt, aber nur der Start geprüft), die Darstellung im Browser (nur AppTest), die Cloud-Rechenzeiten der Live-Knöpfe und die Aussagen über Zahlen, die die README nicht nennt.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Kopf, Ring, sechs Experimente mit Verdikt, Grenzen, Formeln |
| `modul_frisch.py` | lädt nach einem Update veränderte Hilfsmodule neu (Streamlit Cloud) |
| `nsr_constants.py` | Regler-Grenzen, feste Annahmen der Experimente, Farben, Presets |
| `nsr_rng.py` | SplitMix64 (skalar), Kopie der Vorlage |
| `nsr_zufall.py` | SplitMix64 zählerbasiert und vektorisiert, Zufalls-Seed je Zelle |
| `nsr_regel184.py` | Regel 184: Tabelle, Schritt, Aufzählung aller Zustände, Einschwingzeit |
| `nsr_nasch.py` | NaSch: Lücken, vier Teilschritte, Schritt mit vorgegebenem Bremsvektor und mit Zufall |
| `nsr_messung.py` | Fluss, Stau-Anteil, Staulänge, Standardfehler, Fenster, erster Halt |
| `nsr_exakt.py` | exakte Markow-Kette für v_max = 1, Formel des unendlichen Rings |
| `nsr_tabellen.py` | Parameter, Schlüssel und Rechenvorschrift der eingefrorenen Tabellen, Leser |
| `nsr_experimente.py` | Rechenvorschriften der Hauptansicht und der sechs Experimente |
| `nsr_evaluation.py` | Kennzahlen und Verdikte als reine Funktionen |
| `nsr_visualization.py` | Plotly-Abbildungen (Achsen gesperrt, Farbskalen mit Beschriftung) |
| `nsr_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Knopf |
| `nsr_layout.py` | Fester Kopf (Stylesheet) |
| `data/nsr_*.json` | eingefrorene Messtabellen (neun Dateien) |
| `tools/nsr_make_tables.py` | erzeugt und prüft die Tabellen (`--check`, `--list`) |
| `tools/nsr_zahlen.py` | druckt die Messzahlen der Tabellen |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Zähl- und Handwerte, Orakel gegen die Definition, Eigenschaften, Presets, Tabellen, Messzahlen, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* Zweispurmodelle, Slow-to-Start, offene Straßen, Ampeln und andere Aktualisierungsreihenfolgen: andere Modelle, hier nicht gemessen.
* Ein Vergleich mit Verkehrsdaten: die Demo macht keine Aussage über reale Straßen.
* Eine selbst bewiesene Formel für v_max > 1: es gibt keine geschlossene; für v_max = 1 wird die Formel aus der Literatur nur gemessen.
* Eine Messung der Einschwingzeit nahe ρ = 1/2 bei sehr langen Läufen und der Fluktuationen im großen Maßstab.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Tabellen neu erzeugen oder prüfen: `python tools/nsr_make_tables.py --check` (Stichprobe je Tabelle), `python tools/nsr_make_tables.py` (alle neu; die größte Tabelle `fein` allein rechnet gut 5 Minuten auf einem Kern).

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
