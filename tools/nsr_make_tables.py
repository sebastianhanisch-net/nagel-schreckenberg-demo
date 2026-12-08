"""Erzeugt und prüft die eingefrorenen Messtabellen `data/nsr_<name>.json` (Messvorschrift: `nsr_tabellen.py`).

    python tools/nsr_make_tables.py                      alle Tabellen neu erzeugen (`fein` allein gut 5 Minuten, alle zusammen gut 10 Minuten auf einem Kern)
    python tools/nsr_make_tables.py --teil fein,laenge   nur diese Tabellen
    python tools/nsr_make_tables.py --check              je Tabelle die billigsten Schlüssel neu rechnen und mit der Datei vergleichen (Band: relativ 1e-9)
    python tools/nsr_make_tables.py --list               Tabellen, Schlüsselzahl, Größe

Ein Rechenprozess, OMP_NUM_THREADS=1. Die Zufallszahlen sind ganzzahlig (SplitMix64) und bitgleich auf jeder Plattform; Mittelwerte weichen höchstens in der letzten Stelle ab.
Zwei Zufalls-Seed-Mengen A und B (verschiedene Basis) gibt es dort, wo ein Befund zwei braucht (fein, laenge, p0)."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nsr_tabellen as T  # noqa: E402

STICHPROBE = 3          # so viele (billigste) Schlüssel je Tabelle prüft --check
TOL = 1e-9


def _zahlen(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _zahlen(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _zahlen(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield float(x)


def gleich(a, b) -> bool:
    za, zb = list(_zahlen(a)), list(_zahlen(b))
    return len(za) == len(zb) and all(math.isclose(x, y, rel_tol=TOL, abs_tol=1e-12) for x, y in zip(za, zb))


def erzeuge(name: str) -> None:
    keys_fn, rechne_fn, _ = T.TABELLEN[name]
    keys = keys_fn()
    t0 = time.time()
    zellen = []
    for i, key in enumerate(keys):
        zellen.append({"key": list(key), "wert": rechne_fn(tuple(key))})
        if (i + 1) % 25 == 0 or i + 1 == len(keys):
            print(f"  {name}: {i + 1} von {len(keys)} Zellen ({time.time() - t0:.0f} s)", flush=True)
    T.DATA_DIR.mkdir(exist_ok=True)
    zeilen = ",\n".join(json.dumps(z, ensure_ascii=False) for z in zellen)
    text = '{"tabelle": "%s", "zellen": [\n%s\n]}\n' % (name, zeilen)
    with open(T.datei(name), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"{name}: {len(keys)} Zellen in {time.time() - t0:.0f} s -> {T.datei(name).name}", flush=True)


def pruefe(name: str) -> int:
    """Rechnet die billigsten Schlüssel neu; gibt die Zahl der Abweichungen zurück."""
    if not T.datei(name).exists():
        print(f"{name}: Datei fehlt")
        return 1
    keys_fn, rechne_fn, kosten = T.TABELLEN[name]
    tabelle = T.lade(name)
    keys = [tuple(k) for k in keys_fn()]
    fehler = 0
    if set(keys) != set(tabelle):
        print(f"{name}: Schlüsselmenge der Datei weicht von der Vorschrift ab ({len(set(keys) ^ set(tabelle))} Unterschiede)")
        fehler += 1
    for key in sorted((k for k in keys if k in tabelle), key=kosten)[:STICHPROBE]:
        neu = rechne_fn(key)
        if not gleich(neu, tabelle[key]):
            print(f"{name}: Schlüssel {key} weicht ab")
            fehler += 1
    print(f"{name}: Stichprobe von {min(STICHPROBE, len(keys))} Schlüsseln, {fehler} Abweichungen")
    return fehler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teil", default="", help="Kommagetrennte Tabellennamen")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    namen = [n for n in a.teil.split(",") if n] or list(T.REIHENFOLGE)
    unbekannt = [n for n in namen if n not in T.TABELLEN]
    if unbekannt:
        sys.exit(f"unbekannte Tabellen: {unbekannt}")
    if a.list:
        for n in T.REIHENFOLGE:
            d = T.datei(n)
            print(f"{n:10s} {'ja' if d.exists() else 'nein'} {d.stat().st_size if d.exists() else 0:8d} Byte")
        return
    if a.check:
        sys.exit(1 if sum(pruefe(n) for n in namen) else 0)
    for n in namen:
        erzeuge(n)


if __name__ == "__main__":
    main()
