"""Regras ∪ transformer ∪ `incompleta` — contra o LLM, na mesma metade.

A pergunta que o usuário fez é "os transformers chegam no nível do GPT?", e a
resposta medida é não (EXP-BRACIS-TRANSFORMERS). Este módulo responde a
pergunta seguinte, que é a útil: **o sistema** chega, e do que ele precisa
para isso.

Três detectores, medidos sozinhos e em união, sobre exatamente as mesmas
citações da metade AJUSTE:

``regras``       `extrair.py`. Tem três famílias, e a `generica` já cobre a
                 citação sem número — foi medido, não suposto: 16 de 17 na
                 metade AJUSTE. A hipótese de que regra ancorada em número
                 não poderia achá-las estava errada.
``transformer``  o checkpoint, com o alinhamento de decodificação (D-21).

A união é por span: um acerto de qualquer detector é um acerto. Isso mede
**complementaridade**, não um sistema pronto — um sistema pronto precisaria
resolver conflito de fronteira entre os três, e isso é trabalho separado.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[1]))

from alinhar import aplicar  # noqa: E402
from gabarito import carregar, texto_do_documento  # noqa: E402
from particao import documentos_da_parte  # noqa: E402

ACEITOS_JURIS = {
    "EXTERNAL_CASE", "EXTERNAL_CASE_ID", "EXTERNAL_CASE_METADATA",
    "EXTERNAL_CASE_TOPIC", "GENERIC_JURIS", "SOURCE_CASE",
}
ACEITOS_LEI = {"LAW", "LAW_REFERENCE"}
PASSOS = ["costurar", "origem", "rubrica", "artigo"]


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    i = min(a[1], b[1]) - max(a[0], b[0])
    if i <= 0:
        return 0.0
    return i / ((a[1] - a[0]) + (b[1] - b[0]) - i)


#: `extrair.py` classifica por `familia`, o tagger por `rotulo`. Traduzir aqui
#: e nao no extrator: o extrator e a linha de base publicada, e mexer nele
#: para caber nesta comparacao mudaria o numero dele.
_FAMILIA = {"identificada": "jurisprudencia", "generica": "jurisprudencia",
            "normativa": "lei"}


def _tipo_do_span(s) -> str | None:
    rotulo = getattr(s, "rotulo", None)
    if rotulo is not None:
        return ("lei" if rotulo in ACEITOS_LEI else
                "jurisprudencia" if rotulo in ACEITOS_JURIS else None)
    return _FAMILIA.get(getattr(s, "familia", ""), None)


def _casa(c, spans) -> bool:
    return any(_tipo_do_span(s) == c.tipo
               and iou((c.inicio, c.fim), (s.inicio, s.fim)) >= 0.5
               for s in spans)


def medir(checkpoint: str, parte: str = "ajuste") -> dict:
    from solucao.avaliar_transformer import prever
    from tagger.modelo.treinar import MODELOS
    from solucao.extrair import extrair

    docs = documentos_da_parte(parte)
    prev = prever(MODELOS / checkpoint)
    ouro = [c for c in carregar() if docs is None or c.documento_id in docs]
    por_doc = collections.defaultdict(list)
    for c in ouro:
        por_doc[c.documento_id].append(c)

    nomes = ["regras", "transformer"]
    achou = {n: collections.Counter() for n in nomes}
    achou["uniao"] = collections.Counter()
    total = collections.Counter()
    so_de: collections.Counter = collections.Counter()
    n_spans = collections.Counter()

    for doc in sorted(por_doc):
        texto = texto_do_documento(doc)
        conj = {
            "regras": list(extrair(texto)),
            "transformer": aplicar(prev.get(doc, []), texto, PASSOS),
        }
        for n, s in conj.items():
            n_spans[n] += len(s)
        for c in por_doc[doc]:
            k = c.classificacao
            total[k] += 1
            total["TOTAL"] += 1
            quem = [n for n in nomes if _casa(c, conj[n])]
            for n in quem:
                achou[n][k] += 1
                achou[n]["TOTAL"] += 1
            if quem:
                achou["uniao"][k] += 1
                achou["uniao"]["TOTAL"] += 1
            if len(quem) == 1:
                so_de[quem[0]] += 1
            elif not quem:
                so_de["ninguém"] += 1

    return {
        "parte": parte, "checkpoint": checkpoint,
        "n_citacoes": total["TOTAL"], "n_documentos": len(por_doc),
        "recall": {
            n: {k: round(achou[n][k] / total[k], 4) for k in sorted(total)}
            for n in [*nomes, "uniao"]},
        "exclusivos": dict(so_de),
        "spans_produzidos": dict(n_spans),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",
                    default="legal-bert-ptbr__r1_v1_tamanho_de_controle")
    ap.add_argument("--parte", default="ajuste",
                    choices=["ajuste", "lacrado", "tudo"])
    a = ap.parse_args()
    r = medir(a.checkpoint, a.parte)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    (AQUI.parent / f"uniao_{a.parte}.json").write_text(
        json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
