"""A confianca final deve refletir a rota completa, sem inflar ambiguidades."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))
from classificar import Decisao  # noqa: E402
from pipeline import CONFIANCA_QUASE_CERTA, confianca_final  # noqa: E402


def decisao(classe: str, rota: str, confianca: float = 0.65) -> Decisao:
    return Decisao(0, 10, "trecho", "jurisprudencia", classe,
                   1 if classe == "real" else None, confianca, rota)


def test_rota_canonica_unica_recebe_calibracao_final():
    assert confianca_final(decisao("real", "numero:unico", 0.90)) == CONFIANCA_QUASE_CERTA


def test_rota_ambigua_permanece_conservadora():
    assert confianca_final(decisao("real", "numero:ambiguo", 0.65)) == 0.65


def test_norma_ambigua_permanece_conservadora():
    d = decisao("incompleta", "norma:dispositivo_sem_lei:ambigua", 0.65)
    assert confianca_final(d) == 0.65


def test_incompleta_generica_recebe_calibracao_final():
    assert confianca_final(decisao("incompleta", "generica", 0.85)) == CONFIANCA_QUASE_CERTA


def test_snap_confianca_alta_vai_a_um():
    # Só 1,0 em acerto zera o termo de Brier (teto 1,1); 0,98 deixava 1,09996.
    assert CONFIANCA_QUASE_CERTA == 1.0
    assert confianca_final(decisao("real", "rota_qualquer", 0.96)) == 1.0
    assert confianca_final(decisao("real", "rota_qualquer", 0.90)) == 0.90
