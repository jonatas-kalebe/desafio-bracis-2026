"""Metade de ajuste, metade lacrada — porque a partir de agora se vai *mexer*.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
Enquanto ninguém tocava no decodificador, medir nos 26 acórdãos era honesto: o
gabarito nunca influenciou nada. A partir do momento em que se ajusta uma regra
de alinhamento **olhando** o número, os 26 viram conjunto de desenvolvimento, e
o número deixa de estimar o que quer que seja — é o mesmo defeito que o 1,083
do desafio tem, só que auto-infligido.

A saída é banal e conhecida: congelar metade antes de começar. Ajusta-se na
metade AJUSTE quantas vezes for preciso; a metade LACRADA é lida **uma vez**,
no fim, e o que sair dela é o que se publica.

A partição é por **documento**, não por citação: citações do mesmo acórdão
compartilham layout, e separá-las vazaria o layout de um lado para o outro.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

AQUI = Path(__file__).resolve().parent.parent
DESTINO = AQUI / "particao_ajuste_lacrado.json"
SEMENTE = 20260908


def _sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def criar(docs: list[str], semente: int = SEMENTE) -> dict:
    """Sorteia 50/50 por documento. Recusa-se a sobrescrever."""
    if DESTINO.exists():
        raise FileExistsError(
            f"{DESTINO} já existe — refazer a partição depois de ter olhado "
            f"a metade lacrada é o mesmo que não ter lacrado nada. Apague à "
            f"mão, e só se souber o que está descartando.")
    ordem = sorted(docs)
    random.Random(semente).shuffle(ordem)
    meio = len(ordem) // 2
    dados = {
        "semente": semente,
        "ajuste": sorted(ordem[:meio]),
        "lacrado": sorted(ordem[meio:]),
    }
    dados["sha256_ajuste"] = _sha(dados["ajuste"])
    dados["sha256_lacrado"] = _sha(dados["lacrado"])
    DESTINO.write_text(json.dumps(dados, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    return dados


def carregar() -> dict:
    d = json.loads(DESTINO.read_text(encoding="utf-8"))
    for parte in ("ajuste", "lacrado"):
        if _sha(d[parte]) != d[f"sha256_{parte}"]:
            raise ValueError(f"partição {parte} foi editada depois de criada")
    return d


def documentos_da_parte(parte: str) -> set[str] | None:
    """`None` para 'tudo' — o chamador não filtra nada."""
    if parte == "tudo":
        return None
    d = carregar()
    if parte not in ("ajuste", "lacrado"):
        raise ValueError(f"parte desconhecida: {parte}")
    return set(d[parte])


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gabarito import documentos
    print(json.dumps(criar(list(documentos())), ensure_ascii=False, indent=1))
