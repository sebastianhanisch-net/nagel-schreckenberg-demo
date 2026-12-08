"""Zufall für die Simulationen: SplitMix64 zählerbasiert und vektorisiert (gleiche Folge wie die Vorlage `nsr_rng.SplitMix64`).

Die Vorlage liefert eine Zahl je Aufruf in reinem Python und wäre für die Mengen dieser Demo (Millionen Bremsentscheidungen je Klick) um Größenordnungen
zu langsam. Die k-te Ausgabe (ab 1) der Vorlage ist `mix(seed + k * GAMMA mod 2^64)`; das lässt sich für ein ganzes Feld auf einmal rechnen. `tests/test_rng.py`
vergleicht beide Fassungen Zahl für Zahl. Reine Ganzzahlarithmetik: auf jeder Plattform bitgleich (kein `math.log`, kein `hash()`).
"""

import numpy as np

from nsr_rng import MASK, SplitMix64

GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_DURCH_2_HOCH_53 = float(1 << 53)


class VecSplitMix64:
    """Zählerbasierter SplitMix64: `random(shape)` gibt ein Feld gleichverteilter Zahlen in [0, 1) mit 53 Bit, zeilenweise in der Reihenfolge der Vorlage."""

    def __init__(self, seed: int):
        self.seed = np.uint64(seed & MASK)
        self.k = 0

    def random(self, shape):
        n = int(np.prod(shape))
        zaehler = np.arange(self.k + 1, self.k + 1 + n, dtype=np.uint64)
        self.k += n
        with np.errstate(over="ignore"):
            z = self.seed + zaehler * GAMMA
            z = (z ^ (z >> _S30)) * _M1
            z = (z ^ (z >> _S27)) * _M2
            z = z ^ (z >> _S31)
        return (z >> _S11).astype(np.float64).reshape(shape) / _DURCH_2_HOCH_53


def zelle_seed(*teile: int) -> int:
    """Zufalls-Seed einer Messzelle aus ganzen Zahlen (Basis der Zufalls-Seed-Menge, p in Hundertstel, L, N, ...): ein SplitMix64-Schritt je Teil, nie `hash()`."""
    s = 0x2545F4914F6CDD1D
    for t in teile:
        s = SplitMix64((s ^ (int(t) & MASK)) & MASK).next_u64()
    return s
