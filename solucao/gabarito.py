"""Leitura do goldenset, com o unescape correto — e a verificação de que ele é.

POR QUE ISTO É UM MÓDULO E NÃO UM ONE-LINER
-------------------------------------------
O ``goldenset.csv`` grava quebra de linha como ``\\n`` **literal** (dois
caracteres), enquanto o ``.txt`` tem a quebra de verdade. Passar essa
substituição por linha de comando corrompe o escape com facilidade — aconteceu
três vezes seguidas aqui, e cada vez produziu um número de "divergências" que
parecia defeito do dataset e era defeito do teste.

O NOME E A CODIFICAÇÃO DO ARQUIVO MUDARAM
-----------------------------------------
A versão final do dataset (15/09/2026) renomeou ``goldenset.csv`` para
``goldenset_offsets.csv`` e passou a gravá-lo com BOM. Ler com ``utf-8`` puro
faz o BOM grudar no primeiro cabeçalho (``﻿nivel``), e aí **toda** linha
levanta `KeyError` em ``l["nivel"]`` — falha barulhenta, mas cujo motivo não
aparece na mensagem. Por isso os dois nomes são aceitos e a leitura é
``utf-8-sig``, que também lê arquivo sem BOM.

A função `carregar` faz o unescape e **confere** que ``texto[inicio:fim]``
reproduz o trecho. Se não reproduzir, levanta: um span que não bate com o texto
inviabiliza o alinhamento por IoU, e é melhor descobrir isso aqui do que depois
de treinar em cima.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

AQUI = Path(__file__).resolve().parent.parent

#: Nomes que o desafio já deu ao mesmo arquivo, do mais recente para o mais
#: antigo. Aceitar os dois deixa o repositório rodar com qualquer uma das
#: versões distribuídas, sem `if` espalhado pelos scripts.
NOMES_DO_GABARITO = ("goldenset_offsets.csv", "goldenset.csv")


@dataclass(frozen=True)
class Citacao:
    nivel: int
    documento_id: str
    citacao_id: str
    inicio: int
    fim: int
    trecho: str
    tipo: str
    classificacao: str
    id_canonico: str | None


def desescapar(valor: str) -> str:
    """``\\n`` literal vira quebra de linha. Só isso — nada de `unicode_escape`.

    `unicode_escape` seria o reflexo natural e está errado: ele decodifica os
    bytes como latin-1 e transforma todo acento em mojibake
    (``Constituição`` -> ``ConstituiÃ§Ã£o``), o que faz o casamento de lei falhar
    justamente nas citações acentuadas.
    """
    return valor.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")


def texto_do_documento(documento_id: str, raiz: Path = AQUI) -> str:
    return (raiz / "txt" / f"{documento_id}.txt").read_text(encoding="utf-8")


def caminho_do_gabarito(raiz: Path = AQUI) -> Path:
    """O goldenset que existir nesta raiz, na ordem de `NOMES_DO_GABARITO`."""
    for nome in NOMES_DO_GABARITO:
        caminho = raiz / nome
        if caminho.exists():
            return caminho
    raise FileNotFoundError(
        f"nenhum goldenset em {raiz}: esperado um de {list(NOMES_DO_GABARITO)}")


def carregar(raiz: Path = AQUI, *, conferir: bool = True) -> list[Citacao]:
    """Lê o gabarito e confere cada span contra o texto do documento."""
    linhas = list(csv.DictReader(
        caminho_do_gabarito(raiz).open(encoding="utf-8-sig")))
    cache: dict[str, str] = {}
    saida: list[Citacao] = []
    divergentes: list[tuple[str, str, str]] = []
    for l in linhas:
        doc = l["documento_id"]
        if doc not in cache:
            cache[doc] = texto_do_documento(doc, raiz)
        inicio, fim = int(l["inicio"]), int(l["fim"])
        trecho = desescapar(l["trecho"])
        real = cache[doc][inicio:fim]
        if conferir and real != trecho:
            divergentes.append((doc, trecho, real))
        saida.append(Citacao(
            nivel=int(l["nivel"]), documento_id=doc, citacao_id=l["citacao_id"],
            inicio=inicio, fim=fim, trecho=real or trecho, tipo=l["tipo"],
            classificacao=l["classificacao"],
            id_canonico=(l.get("id_canonico") or "").strip() or None,
        ))
    if divergentes:
        amostra = "\n".join(f"  {d}: csv={t!r} txt={r!r}"
                            for d, t, r in divergentes[:3])
        raise ValueError(
            f"{len(divergentes)} spans do gabarito não reproduzem o texto:\n"
            f"{amostra}")
    return saida


def documentos(raiz: Path = AQUI) -> list[str]:
    return sorted(p.stem for p in (raiz / "txt").glob("*.txt"))


if __name__ == "__main__":
    import collections
    import json

    cits = carregar()
    print(json.dumps({
        "citacoes": len(cits),
        "documentos": len(documentos()),
        "spans_conferidos": "todos batem com o texto",
        "por_classe": dict(collections.Counter(c.classificacao for c in cits)),
        "por_tipo": dict(collections.Counter(c.tipo for c in cits)),
        "por_nivel": dict(collections.Counter(c.nivel for c in cits)),
    }, ensure_ascii=False, indent=2))
