"""Zufall: die Kopie der SplitMix64-Vorlage, die vektorisierte Fassung gegen die Vorlage Zahl für Zahl, die Zufalls-Seeds der Messzellen."""

from pathlib import Path

import numpy as np
import pytest

from nsr_rng import SplitMix64
from nsr_zufall import VecSplitMix64, zelle_seed

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def test_kopie_stimmt_mit_der_vorlage_ueberein_falls_vorhanden():
    if not VORLAGE.exists():
        pytest.skip("Vorlage liegt nicht neben dem Repo (CI)")
    assert (ROOT / "nsr_rng.py").read_bytes() == VORLAGE.read_bytes()


def test_bekannte_werte_der_vorlage():
    """Die ersten drei Ausgaben von SplitMix64(0) (veröffentlichte Referenzfolge des Verfahrens)."""
    g = SplitMix64(0)
    assert [g.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_vektorisierte_fassung_gleicht_der_vorlage_zahl_fuer_zahl():
    for seed in (0, 1, 12345, 2 ** 63 + 5, 2 ** 64 - 1):
        a = VecSplitMix64(seed)
        b = SplitMix64(seed)
        x = np.concatenate([a.random((7, 3)).ravel(), a.random((5,)), a.random((2, 2)).ravel()])
        y = np.array([b.random() for _ in range(len(x))])
        assert np.array_equal(x, y), seed


def test_werte_im_halboffenen_intervall_und_gleichverteilt():
    u = VecSplitMix64(7).random((200000,))
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.005
    assert abs(np.mean(u < 0.3) - 0.3) < 0.005


def test_zelle_seed_ist_deterministisch_und_trennt_zellen():
    assert zelle_seed(7001, 30, 1200, 60, 5) == zelle_seed(7001, 30, 1200, 60, 5)
    seeds = {zelle_seed(7001, p, 1200, N, 5) for p in (0, 5, 10, 20, 30, 40, 50) for N in range(0, 400, 12)}
    assert len(seeds) == 7 * len(range(0, 400, 12))
    assert zelle_seed(7001, 1, 2) != zelle_seed(7001, 2, 1)
    assert zelle_seed(7001, 5) != zelle_seed(7002, 5)
