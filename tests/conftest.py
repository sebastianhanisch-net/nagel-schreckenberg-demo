"""Gemeinsame Einstellungen: Importpfad der Demo und eine Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """Ring mit L = 10 und drei Fahrzeugen auf den Plätzen 0, 2, 7 (Lücken 1, 4, 2); Handrechnung in tests/test_nasch.py."""
    return {"L": 10, "pos": (0, 2, 7), "v": (0, 0, 0)}
