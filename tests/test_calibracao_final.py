"""A confianca final deve refletir a rota completa, sem inflar ambiguidades."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scratch_executar_pipeline_bracis import (  # noqa: E402
    CONFIANCA_QUASE_CERTA, DecisaoCanonico, confianca_final,
)


def decisao(classe: str, rota: str, confianca: float = 0.65) -> DecisaoCanonico:
    return DecisaoCanonico(0, 10, "trecho", "jurisprudencia", classe,
                           1 if classe == "real" else None, confianca, rota)


def test_rota_canonica_unica_recebe_calibracao_final():
    d = decisao("real", "numero:unico", 0.90)
    assert confianca_final(d, "COMPLETA", {}) == CONFIANCA_QUASE_CERTA


def test_rota_ambigua_permanece_conservadora():
    d = decisao("real", "numero:ambiguo", 0.65)
    assert confianca_final(d, "COMPLETA", {}) == 0.65


def test_incompleta_recebe_probabilidade_da_predicao_integral():
    d = decisao("incompleta", "generica", 0.85)
    assert confianca_final(d, "INCOMPLETA", {"INCOMPLETA": 0.51}) == CONFIANCA_QUASE_CERTA
