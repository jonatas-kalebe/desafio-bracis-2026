"""Onde estão os pesos — uma só regra para `bracos` e `detector` (sem importar torch).

Ordem: `BRACIS_ARTEFATOS`; senão `<repo>/artifacts` se existir (o repositório da
avaliação: é onde `baixar_pesos.py` grava); senão `<monorepo>/artifacts`.

Até 01/10/2026 os dois módulos usavam só `parents[1]`, um nível ACIMA do
repositório standalone: sem Docker (que define `BRACIS_ARTEFATOS`), o neural não
achava os pesos baixados e a execução caía inteira para as regras.
"""
from __future__ import annotations

import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def pasta_artefatos() -> Path:
    if os.environ.get("BRACIS_ARTEFATOS"):
        return Path(os.environ["BRACIS_ARTEFATOS"])
    for p in (_REPO / "artifacts", _REPO.parent / "artifacts"):
        if p.is_dir():
            return p
    return _REPO / "artifacts"
