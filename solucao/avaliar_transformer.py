"""O tagger contra gabarito **humano** — o primeiro que este projeto tem.

    python -m solucao.avaliar_transformer --checkpoint legal-bert-ptbr__r1_v1

POR QUE ISTO IMPORTA MAIS DO QUE PARECE
---------------------------------------
Todo número do tagger até agora foi medido contra rótulo de máquina: trilha
determinística, grafo de citações, teacher LLM. `confirmacao_100.parquet` e
`hard_gate_amostra.parquet` têm `fonte_anotacao = deterministica`; os arquivos
`HUMAN_CHECK_*` são o material **preparado** para uma pessoa conferir, e a
conferência não aconteceu. Ou seja: **não existe gold humano no projeto**, e
um F1 de 0,94 contra rótulo de regra mede concordância com a regra.

O goldenset do desafio BRACIS é gold humano de verdade — anotado pela
JusBrasil, em tribunais que o tagger nunca viu (STM, TST), por pessoas que
nunca leram o nosso guia. É a avaliação externa mais dura que existe hoje, e
é de graça.

O QUE SE MEDE E O QUE **NÃO** SE MEDE
-------------------------------------
**Recall, sim.** "Das citações que um humano marcou, quantas o modelo achou?"
é uma pergunta bem posta, e a resposta é comparável entre modelos.

**Precisão, não.** O goldenset anota as citações que o desafio escolheu — 195
em 26 acórdãos —, não todas as que existem no texto. Um tagger que marca toda
citação do documento vai "errar" centenas de vezes contra um gabarito que
nunca pretendeu ser exaustivo. Reportar essa precisão como se fosse do modelo
seria o mesmo erro que `supervisao_parcial.py` documenta no round 0, só que
maior. Por isso as detecções fora do gabarito saem como **contagem**, não
como falso positivo.

O critério de casamento é IoU >= 0,5, o mesmo do desafio.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[1]))

from gabarito import carregar, documentos, texto_do_documento  # noqa: E402


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    uniao = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / uniao if uniao else 0.0


#: Que rótulo do tagger conta como "achou" para cada `tipo` do gabarito.
#: `EXTERNAL_CASE_METADATA` entra em jurisprudência porque a ficha
#: bibliográfica é parte da citação — e a classe `incompleta` do desafio é
#: literalmente ficha sem número ("julgado do STF de 2024, Rel. Fulano").
ACEITOS = {
    "jurisprudencia": {
        "EXTERNAL_CASE", "EXTERNAL_CASE_ID", "EXTERNAL_CASE_METADATA",
        "EXTERNAL_CASE_TOPIC", "GENERIC_JURIS",
    },
    "lei": {"LAW", "LAW_REFERENCE"},
}


def prever(caminho: Path, lote: int = 8, max_len: int = 512) -> dict[str, list]:
    """Roda o checkpoint sobre os 26 acórdãos. `{documento_id: [spans]}`."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from tagger.esquema import TeachingPacket
    from tagger.avaliacao.supervisao_parcial import _espaco_do_checkpoint
    from tagger.modelo.dados import Config
    from tagger.modelo.treinar import prever_conjunto

    espaco = _espaco_do_checkpoint(caminho)
    packets = [
        TeachingPacket(
            packet_id=d, doc_id=d, tribunal="BRACIS", texto=texto_do_documento(d)
        )
        for d in documentos()
    ]
    tok = AutoTokenizer.from_pretrained(caminho)
    modelo = AutoModelForTokenClassification.from_pretrained(caminho).cuda().eval()
    pares = prever_conjunto(modelo, tok, packets, Config(max_len=max_len, espaco=espaco), lote)
    del modelo
    torch.cuda.empty_cache()
    return {p.packet_id: prev for p, (_, _, prev) in zip(packets, pares)}


def medir(previsoes: dict[str, list]) -> dict:
    cits = carregar()
    por_doc: dict[str, list] = collections.defaultdict(list)
    for c in cits:
        por_doc[c.documento_id].append(c)

    achou: collections.Counter = collections.Counter()
    total: collections.Counter = collections.Counter()
    perdidos: list[str] = []
    extras = 0
    usados_por_doc: dict[str, set] = {}

    for doc in documentos():
        preds = previsoes.get(doc, [])
        usados: set[int] = set()
        for c in por_doc[doc]:
            chave = f"{c.tipo}/{c.classificacao}"
            total[chave] += 1
            total[c.tipo] += 1
            total["TOTAL"] += 1
            aceitos = ACEITOS.get(c.tipo, set())
            melhor, melhor_v = None, 0.0
            for k, s in enumerate(preds):
                if k in usados or s.rotulo not in aceitos:
                    continue
                v = iou((c.inicio, c.fim), (s.inicio, s.fim))
                if v >= 0.5 and v > melhor_v:
                    melhor, melhor_v = k, v
            if melhor is None:
                if len(perdidos) < 15:
                    perdidos.append(f"[{chave}] {c.trecho[:56]!r}")
            else:
                usados.add(melhor)
                achou[chave] += 1
                achou[c.tipo] += 1
                achou["TOTAL"] += 1
        usados_por_doc[doc] = usados
        extras += len(preds) - len(usados)

    return {
        "recall": {
            k: {"achou": achou[k], "de": total[k],
                "taxa": round(achou[k] / total[k], 4) if total[k] else 0.0}
            for k in sorted(total)
        },
        "deteccoes_fora_do_gabarito": extras,
        "perdidos": perdidos,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True,
                    help="nome da pasta em derivado/tagger/modelos, ou caminho")
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    args = ap.parse_args()

    from tagger.modelo.treinar import MODELOS

    caminho = Path(args.checkpoint)
    if not caminho.exists():
        caminho = MODELOS / args.checkpoint
    if not caminho.exists():
        print(f"checkpoint não encontrado: {args.checkpoint}")
        print(f"há em {MODELOS}: {', '.join(sorted(p.name for p in MODELOS.iterdir() if p.is_dir()))}")
        return 2

    r = medir(prever(caminho, args.lote, args.max_len))
    r["checkpoint"] = caminho.name
    print(json.dumps(r, ensure_ascii=False, indent=1))

    destino = AQUI.parent / f"medida_transformer_{caminho.name}.json"
    destino.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
