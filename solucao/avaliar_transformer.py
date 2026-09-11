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
from alinhar import aplicar  # noqa: E402
from particao import documentos_da_parte  # noqa: E402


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

    # `prever_conjunto` CONCATENA as janelas de 512 tokens sem desduplicar, e
    # com metade de sobreposicao uma citacao na regiao comum sai duas vezes.
    # Medido nesta metade: 150 spans crus, 121 distintos, 29 copias exatas.
    # Contar as copias daria ao modelo um "melhor de quatro" que ele nao
    # ganhou, e inflaria `deteccoes_fora_do_gabarito` com ruido de janela.
    # A desduplicacao entra AQUI, e nao em `prever_conjunto`, porque aquele
    # caminho tambem alimenta as rodadas LOCO -- trocar o decodificador com
    # um treino em curso deixaria metade das rodadas medida de outro jeito.
    from tagger.modelo.desduplicar import desduplicar
    return {p.packet_id: desduplicar(prev)
            for p, (_, _, prev) in zip(packets, pares)}


def medir(previsoes: dict[str, list], *, passos: list[str] | None = None,
          parte: str = "tudo") -> dict:
    """`passos` alinha a decodificacao; `parte` restringe a metade AJUSTE."""
    passos = passos or []
    so_estes = documentos_da_parte(parte)
    aceitos_juris = set(ACEITOS["jurisprudencia"])
    if "origem" in passos:
        # Pergunta diferente, nao conserto: ver alinhar.__doc__.
        aceitos_juris.add("SOURCE_CASE")
    aceita = {"jurisprudencia": aceitos_juris, "lei": ACEITOS["lei"]}
    cits = carregar()
    por_doc: dict[str, list] = collections.defaultdict(list)
    for c in cits:
        por_doc[c.documento_id].append(c)

    achou: collections.Counter = collections.Counter()
    total: collections.Counter = collections.Counter()
    perdidos: list[str] = []
    frouxo: collections.Counter = collections.Counter()
    contidos: collections.Counter = collections.Counter()
    ious_perdidos: list[float] = []
    extras = 0
    usados_por_doc: dict[str, set] = {}

    for doc in documentos():
        if so_estes is not None and doc not in so_estes:
            continue
        preds = previsoes.get(doc, [])
        if passos:
            preds = aplicar(preds, texto_do_documento(doc), passos)
        usados: set[int] = set()
        for c in por_doc[doc]:
            chave = f"{c.tipo}/{c.classificacao}"
            total[chave] += 1
            total[c.tipo] += 1
            total["TOTAL"] += 1
            aceitos = aceita.get(c.tipo, set())
            melhor, melhor_v = None, 0.0
            for k, s in enumerate(preds):
                if k in usados or s.rotulo not in aceitos:
                    continue
                v = iou((c.inicio, c.fim), (s.inicio, s.fim))
                if v >= 0.5 and v > melhor_v:
                    melhor, melhor_v = k, v
            if melhor is None:
                # REFUTACAO: o span perdido foi *nao detectado*, ou foi
                # detectado com fronteira diferente? Nosso tagger marca so o
                # numero; o gabarito do BRACIS marca a citacao inteira
                # ("Recurso em Habeas Corpus n 57.763/PR"). Com IoU >= 0,5
                # isso reprova uma deteccao correta. Aqui se mede quanto do
                # buraco e convencao de fronteira e quanto e cegueira.
                sobrepoe = max(
                    (iou((c.inicio, c.fim), (s.inicio, s.fim))
                     for s in preds if s.rotulo in aceitos),
                    default=0.0)
                contido = any(
                    s.rotulo in aceitos and s.inicio >= c.inicio and s.fim <= c.fim
                    and s.fim > s.inicio
                    for s in preds)
                if sobrepoe > 0.0:
                    frouxo[chave] += 1
                    frouxo["TOTAL"] += 1
                    ious_perdidos.append(round(sobrepoe, 3))
                if contido:
                    contidos[chave] += 1
                    contidos["TOTAL"] += 1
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
        "parte": parte,
        "alinhamento": passos,
        "documentos": len(so_estes) if so_estes is not None else len(list(documentos())),
        "deteccoes_fora_do_gabarito": extras,
        # Diagnostico, NAO metrica: quantos dos perdidos tinham alguma
        # deteccao sobreposta. `taxa_frouxa` e o recall que sairia se
        # qualquer sobreposicao contasse -- teto otimista, nao resultado.
        "fronteira": {
            "perdidos_com_sobreposicao": frouxo["TOTAL"],
            "perdidos_com_predicao_contida": contidos["TOTAL"],
            "taxa_estrita": round(achou["TOTAL"] / total["TOTAL"], 4) if total["TOTAL"] else 0.0,
            "taxa_frouxa": round((achou["TOTAL"] + frouxo["TOTAL"]) / total["TOTAL"], 4)
            if total["TOTAL"] else 0.0,
            "ious_dos_perdidos": sorted(ious_perdidos, reverse=True)[:20],
            "por_classe": {k: frouxo[k] for k in sorted(frouxo) if k != "TOTAL"},
        },
        "perdidos": perdidos,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True,
                    help="nome da pasta em derivado/tagger/modelos, ou caminho")
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--parte", default="ajuste",
                    choices=["ajuste", "lacrado", "tudo"],
                    help="metade lacrada so se le UMA vez, no fim")
    ap.add_argument("--alinhar", default="",
                    help="costurar,rubrica,artigo,origem (vazio = cru)")
    args = ap.parse_args()

    from tagger.modelo.treinar import MODELOS

    caminho = Path(args.checkpoint)
    if not caminho.exists():
        caminho = MODELOS / args.checkpoint
    if not caminho.exists():
        print(f"checkpoint não encontrado: {args.checkpoint}")
        print(f"há em {MODELOS}: {', '.join(sorted(p.name for p in MODELOS.iterdir() if p.is_dir()))}")
        return 2

    passos = [x for x in args.alinhar.split(",") if x]
    r = medir(prever(caminho, args.lote, args.max_len),
              passos=passos, parte=args.parte)
    r["checkpoint"] = caminho.name
    print(json.dumps(r, ensure_ascii=False, indent=1))

    sufixo = f"_{args.parte}" + (f"_{'+'.join(passos)}" if passos else "")
    # As medidas ficam em `medidas/` (versionadas: só números, nada do goldenset).
    destino = AQUI.parent / "medidas" / f"medida_transformer_{caminho.name}{sufixo}.json"
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
