"""Isolamento entre testes: `IndiceCanonico.construir` refaz as tabelas de súmulas
e dispositivos de `normativos` a partir da base que recebe (a da avaliação final
é outra). Testes que montam bases sintéticas não podem deixar essas tabelas
trocadas para os testes seguintes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solucao"))

import normativos  # noqa: E402


@pytest.fixture(autouse=True)
def _tabelas_normativas_restauradas():
    s, d = dict(normativos.SUMULAS), dict(normativos.DISPOSITIVOS)
    yield
    normativos.SUMULAS.clear()
    normativos.SUMULAS.update(s)
    normativos.DISPOSITIVOS.clear()
    normativos.DISPOSITIVOS.update(d)
