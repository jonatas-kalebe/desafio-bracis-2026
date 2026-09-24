"""Onde estão os insumos oficiais do desafio — um só lugar decide.

Os insumos (textos, gabarito, base canônica, métrica) são de TERCEIROS e não
entram no repositório público. A ordem de busca é:

1. variável de ambiente ``BRACIS_DADOS`` (pasta com ``desafio1_bracis.db``,
   ``goldenset.csv`` e ``txt/``);
2. ``<monorepo>/dados_bracis/oficial_v2`` — o release oficial VIGENTE, versionado
   no monorepo privado (ver ``dados_bracis/PROVENIENCIA.md``);
3. a própria pasta ``bracis/`` — o layout do repositório público, onde quem
   reproduz copia os arquivos do zip oficial.

Antes de 23/09/2026 tudo lia ``bracis/`` com o release v1 (superado). Centralizar
aqui evita que um módulo leia uma versão e outro módulo leia outra.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

BRACIS = Path(__file__).resolve().parents[1]
MONOREPO_V2 = BRACIS.parent / "dados_bracis" / "oficial_v2"


def raiz_dados() -> Path:
    env = os.environ.get("BRACIS_DADOS")
    if env:
        return Path(env)
    if (MONOREPO_V2 / "desafio1_bracis.db").exists():
        return MONOREPO_V2
    return BRACIS


def banco() -> Path:
    return raiz_dados() / "desafio1_bracis.db"


def metrica():
    """O módulo ``kaggle_metric`` oficial, carregado da pasta de dados."""
    for pasta in (raiz_dados(), BRACIS):
        arq = pasta / "kaggle_metric.py"
        if arq.exists():
            spec = importlib.util.spec_from_file_location("kaggle_metric", arq)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("kaggle_metric.py não encontrado (insumo oficial do desafio)")
