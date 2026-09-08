"""Seis políticas de ensemble Regras × Transformer — medidas só na metade AJUSTE.

    python -m solucao.uniao --politicas
    python -m solucao.uniao                 # a tabela antiga, de recall

A PERGUNTA QUE ESTE MÓDULO RESPONDE
-----------------------------------
A versão anterior deste arquivo media **recall de união**: uma citação de ouro
conta como achada se qualquer detector a achou. Isso mede complementaridade e
não mede sistema nenhum — não existe saída, então não existe precisão, não
existe vazamento e não existe overmask. Aqui o ensemble é **materializado**:
cada política produz um conjunto de spans de verdade, e é sobre esse conjunto
que tudo é medido.

AS SEIS POLÍTICAS
-----------------
``RULES``            `extrair.py`, sozinho.
``TRANSFORMER``      o checkpoint com o alinhamento de decodificação (D-21).
``UNION``            regras ∪ transformer; um span do transformer que duplica
                     um span das regras (IoU >= 0,5, mesmo tipo) é descartado.
``INTERSECTION``     só os spans das regras que o transformer confirma.
``RULES+CONF``       regras ∪ transformer, mas o transformer só entra com
                     escore >= τ. O escore vem das **probabilidades** do
                     cache (média de ``1 − p(O)`` sobre os tokens do span
                     cru), nunca do argmax.
``RULES+FALLBACK``   as regras mandam; o transformer só entra onde as regras
                     não marcaram **nada** (zero caractere em comum).

QUEM VENCE O CONFLITO DE FRONTEIRA, E POR QUÊ ISSO É DECLARADO
--------------------------------------------------------------
Quando os dois marcam a mesma citação com bordas diferentes, o span das
**regras** é o que fica, em todas as políticas que fundem. Não é neutro: as
regras têm recall 0,9271 contra este gabarito e o transformer 0,6354, e a
diferença é quase toda de fronteira (D-21). Escolher o span do transformer
inverteria o resultado por um motivo que não é qualidade de detecção. A
escolha está aqui, num lugar só, para poder ser trocada e remedida.

CONTRA QUE OURO ISTO É MEDIDO — LEIA ANTES DE CITAR QUALQUER NÚMERO
-------------------------------------------------------------------
Ouro **humano** (JusBrasil), 96 citações, 13 acórdãos. D-25 mostra que os
mesmos dois sistemas trocam de lugar quando o ouro é de máquina: lá as regras
fazem 0,2402 e o transformer 0,9469, porque 62,8% do ouro de máquina foi
escrito pelo próprio motor de regras. Nenhuma frase deste módulo sobre "qual é
melhor" vale sem o qualificador *contra ouro humano*.

E O GABARITO NÃO É EXAUSTIVO
----------------------------
O BRACIS anota as citações que ele plantou — não anota o número do próprio
processo no cabeçalho (`Autos nº 8416083-51.2022.3.07.4978`), nem OAB, nem
`fls. 143/925`. Um detector que marca essas coisas está certo e o gabarito o
chama de falso positivo. Por isso a precisão sai com o nome que ela tem
(`precisao_contra_gabarito_nao_exaustivo`) e é **piso**, não estimativa; a
tabela de clusters (`erros.py`) diz quantos dos falsos positivos são
exatamente esses três casos.

REGRA 0
-------
Só a metade AJUSTE é lida. A metade LACRADA não entra nem na inferência: os
packets do modelo são montados apenas com os documentos de AJUSTE, então
nenhum tensor da metade lacrada chega a existir. `--parte lacrado` exige uma
bandeira explícita que ninguém digita por engano.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from dataclasses import dataclass
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ_DESAFIO = AQUI.parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ))

from alinhar import Span as SpanAlinhado, aplicar  # noqa: E402
from gabarito import carregar, texto_do_documento  # noqa: E402
from particao import documentos_da_parte  # noqa: E402

LOGS = RAIZ / "derivado" / "tagger" / "logs"
CACHE = LOGS / "cache_bracis"

#: O checkpoint que lidera o ranking alinhado (0,6354 na metade AJUSTE) e que
#: D-24 marca como **limpo** quanto ao lacre humano — a família `r1_v1` inteira
#: sorteou os 800 trechos de `dev + teste`, então nenhum entrou no treino.
CHECKPOINT = "legal-bert-ptbr__r1_v1_tamanho_de_controle"

#: Rótulos do tagger que contam como detecção de jurisprudência. `SOURCE_CASE`
#: entra por D-22: o BRACIS pergunta "isto é uma citação?", e a resposta é sim
#: mesmo quando é a citação do próprio caso. Isto **não** vale para máscara.
ACEITOS_JURIS = {
    "EXTERNAL_CASE", "EXTERNAL_CASE_ID", "EXTERNAL_CASE_METADATA",
    "EXTERNAL_CASE_TOPIC", "GENERIC_JURIS", "SOURCE_CASE",
}
ACEITOS_LEI = {"LAW", "LAW_REFERENCE"}
PASSOS = ["costurar", "origem", "rubrica", "artigo"]

#: `extrair.py` classifica por `familia`, o tagger por `rotulo`. A tradução
#: mora aqui e não no extrator: o extrator é a linha de base publicada, e
#: mexer nele para caber nesta comparação mudaria o número dele.
_FAMILIA = {"identificada": "jurisprudencia", "generica": "jurisprudencia",
            "normativa": "lei"}

#: A grade de τ do gate de confiança. Fixa e declarada: escolher a grade depois
#: de ver a curva é escolher o vencedor.
GRADE_TAU = tuple(round(0.05 * i, 2) for i in range(21))

POLITICAS = ("RULES", "TRANSFORMER", "UNION", "INTERSECTION",
             "RULES+CONF", "RULES+FALLBACK")


# ---------------------------------------------------------------------------
# Geometria
# ---------------------------------------------------------------------------


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    i = min(a[1], b[1]) - max(a[0], b[0])
    if i <= 0:
        return 0.0
    return i / ((a[1] - a[0]) + (b[1] - b[0]) - i)


def _fundir(intervalos: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """União de intervalos. Sem isto, um caractere coberto por duas previsões
    contaria duas vezes e "texto removido" passaria de 100%."""
    saida: list[list[int]] = []
    for a, b in sorted(intervalos):
        if saida and a <= saida[-1][1]:
            saida[-1][1] = max(saida[-1][1], b)
        else:
            saida.append([a, b])
    return [(a, b) for a, b in saida]


def _cobertos(a: int, b: int, cobertura: list[tuple[int, int]]) -> int:
    return sum(max(0, min(b, y) - max(a, x)) for x, y in cobertura)


# ---------------------------------------------------------------------------
# A unidade de saída
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Deteccao:
    """Um span que uma política de fato emite.

    `escore` é 1,0 para as regras — não porque a regra seja infalível, mas
    porque ela não produz probabilidade nenhuma, e inventar uma faria o gate
    de confiança comparar duas escalas diferentes fingindo que são uma.
    """

    inicio: int
    fim: int
    tipo: str          # jurisprudencia | lei
    origem: str        # regras | transformer
    rotulo: str        # rótulo cru (`familia` do extrator ou rótulo do tagger)
    texto: str
    escore: float = 1.0

    @property
    def chave(self) -> tuple[int, int, str]:
        return (self.inicio, self.fim, self.tipo)


def _tipo_do_rotulo(rotulo: str) -> str | None:
    if rotulo in ACEITOS_LEI:
        return "lei"
    if rotulo in ACEITOS_JURIS:
        return "jurisprudencia"
    return None


# ---------------------------------------------------------------------------
# Detectores
# ---------------------------------------------------------------------------


def spans_das_regras(texto: str, *, sumula_e_jurisprudencia: bool = False
                     ) -> list[Deteccao]:
    """`extrair.py`, com a tradução `familia -> tipo` do `classificar.py`.

    `sumula_e_jurisprudencia` é um **diagnóstico**, não uma política: troca só
    o `tipo` das súmulas, sem tocar em span nenhum. Ver `diagnostico_sumula`.
    Nada aqui é a saída publicada do extrator — `extrair.py` e
    `classificar.py` não são tocados.
    """
    from extrair import RX_SUMULA, extrair
    fora = []
    for s in extrair(texto):
        tipo = _FAMILIA.get(s.familia)
        if tipo is None:
            continue
        if (sumula_e_jurisprudencia and tipo == "lei"
                and RX_SUMULA.search(s.trecho)):
            tipo = "jurisprudencia"
        fora.append(Deteccao(s.inicio, s.fim, tipo, "regras", s.familia,
                             s.trecho, 1.0))
    return fora


def spans_do_transformer(
    texto: str, crus: list, escore_de: dict[tuple[int, int], float],
) -> list[Deteccao]:
    """Alinha (D-21) e carrega o escore do span **cru** para o span alinhado.

    O escore é medido antes do alinhamento de propósito. `rubrica` estende à
    esquerda sobre `AgRg no AREsp`, cujos tokens o modelo classificou como
    `O`: medir a confiança depois da extensão mediria o quanto o passo de
    alinhamento diluiu o escore, e não o quanto o modelo acreditou na citação.
    Um span alinhado que engloba vários crus recebe a média ponderada por
    comprimento — a mesma conta que `_rotulo_dominante` usa para escolher o
    rótulo, para que escore e rótulo não venham de critérios diferentes.
    """
    alinhados = aplicar(crus, texto, PASSOS)
    fora = []
    for s in alinhados:
        tipo = _tipo_do_rotulo(s.rotulo)
        if not tipo:
            continue
        peso = num = 0
        acc = 0.0
        for (a, b), e in escore_de.items():
            if a < s.fim and s.inicio < b:
                n = b - a
                acc += e * n
                peso += n
                num += 1
        escore = acc / peso if peso else 0.0
        fora.append(Deteccao(s.inicio, s.fim, tipo, "transformer", s.rotulo,
                             texto[s.inicio:s.fim], round(escore, 6)))
    return fora


# ---------------------------------------------------------------------------
# Os combinadores
# ---------------------------------------------------------------------------


def _duplica(s: Deteccao, base: list[Deteccao], limiar: float = 0.5) -> bool:
    return any(o.tipo == s.tipo and iou((s.inicio, s.fim), (o.inicio, o.fim)) >= limiar
               for o in base)


def _toca(s: Deteccao, base: list[Deteccao]) -> bool:
    return any(s.inicio < o.fim and o.inicio < s.fim for o in base)


def combinar(politica: str, regras: list[Deteccao], transf: list[Deteccao],
             tau: float = 0.0) -> list[Deteccao]:
    """Materializa a saída da política. Uma função, seis ramos, nenhum estado."""
    if politica == "RULES":
        return list(regras)
    if politica == "TRANSFORMER":
        return list(transf)
    if politica == "UNION":
        return [*regras, *(s for s in transf if not _duplica(s, regras))]
    if politica == "INTERSECTION":
        return [r for r in regras if _duplica(r, transf)]
    if politica == "RULES+CONF":
        return [*regras, *(s for s in transf
                           if s.escore >= tau and not _duplica(s, regras))]
    if politica == "RULES+FALLBACK":
        return [*regras, *(s for s in transf if not _toca(s, regras))]
    raise ValueError(f"política desconhecida: {politica}")


# ---------------------------------------------------------------------------
# Casamento e métricas
# ---------------------------------------------------------------------------


def casar(ouro: list, preds: list[Deteccao], limiar: float = 0.5
          ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Guloso por IoU decrescente, **um para um**, com o tipo tendo de bater.

    Um-para-um importa: a versão anterior perguntava "existe alguma previsão
    que casa?", e nesse regime uma única previsão larga pode ser creditada por
    duas citações de ouro vizinhas. O recall sobe sem que nada tenha sido
    detectado a mais, e a precisão fica indefinida — não dá para dizer quantas
    previsões foram aproveitadas se uma delas conta duas vezes.

    Desempate por `(-iou, gi, pi)` e não pela ordem do `set`: empate resolvido
    por ordem de hash faz o número mudar entre execuções.
    """
    cand = []
    for gi, g in enumerate(ouro):
        for pi, p in enumerate(preds):
            if p.tipo != g.tipo:
                continue
            v = iou((g.inicio, g.fim), (p.inicio, p.fim))
            if v >= limiar:
                cand.append((-v, gi, pi))
    cand.sort()
    usados_g: set[int] = set()
    usados_p: set[int] = set()
    pares: list[tuple[int, int]] = []
    for _, gi, pi in cand:
        if gi in usados_g or pi in usados_p:
            continue
        usados_g.add(gi)
        usados_p.add(pi)
        pares.append((gi, pi))
    return (pares,
            [i for i in range(len(ouro)) if i not in usados_g],
            [i for i in range(len(preds)) if i not in usados_p])


def medir_politica(dados: list[dict], politica: str, tau: float = 0.0) -> dict:
    """Todas as métricas de uma política sobre todos os documentos da parte."""
    vp = fp = fn = 0
    por_classe: collections.Counter = collections.Counter()
    total_classe: collections.Counter = collections.Counter()
    achados: set[tuple[str, str]] = set()      # (doc, citacao_id)
    perdidos: set[tuple[str, str]] = set()

    chars_ouro = chars_ouro_cobertos = 0
    chars_ouro_juris = chars_ouro_juris_cobertos = 0
    chars_doc = chars_mascarados = chars_fora_do_ouro = 0
    docs_vazando = docs_contaminados = 0
    spans_sem_ouro = 0
    n_spans = 0

    for d in dados:
        ouro, texto = d["ouro"], d["texto"]
        preds = combinar(politica, d["regras"], d["transformer"], tau)
        n_spans += len(preds)
        pares, sem_g, sem_p = casar(ouro, preds)
        vp += len(pares)
        fn += len(sem_g)
        fp += len(sem_p)
        for gi, _ in pares:
            c = ouro[gi]
            por_classe[c.classificacao] += 1
            achados.add((c.documento_id, c.citacao_id))
        for gi in sem_g:
            perdidos.add((ouro[gi].documento_id, ouro[gi].citacao_id))
        for c in ouro:
            total_classe[c.classificacao] += 1

        cobertura = _fundir([(p.inicio, p.fim) for p in preds])
        cobertura_ouro = _fundir([(c.inicio, c.fim) for c in ouro])
        chars_doc += len(texto)
        chars_mascarados += sum(b - a for a, b in cobertura)
        for a, b in cobertura:
            chars_fora_do_ouro += (b - a) - _cobertos(a, b, cobertura_ouro)

        vazou = contaminado = False
        for c in ouro:
            n = c.fim - c.inicio
            cob = _cobertos(c.inicio, c.fim, cobertura)
            chars_ouro += n
            chars_ouro_cobertos += cob
            if c.tipo == "jurisprudencia":
                chars_ouro_juris += n
                chars_ouro_juris_cobertos += cob
            if cob == 0:
                vazou = True
            if cob < n:
                # Cobertura parcial já contamina: metade de um número de
                # processo continua sendo um número de processo pesquisável.
                contaminado = True
        docs_vazando += int(vazou)
        docs_contaminados += int(contaminado)

        for p in preds:
            if not any(p.inicio < c.fim and c.inicio < p.fim for c in ouro):
                spans_sem_ouro += 1

    n_ouro = vp + fn
    prec = vp / (vp + fp) if vp + fp else 0.0
    rec = vp / n_ouro if n_ouro else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n_docs = len(dados)
    return {
        "politica": politica,
        "tau": tau if politica == "RULES+CONF" else None,
        "n_spans_emitidos": n_spans,
        "vp": vp, "fp": fp, "fn": fn,
        "recall": round(rec, 4),
        "precisao_contra_gabarito_nao_exaustivo": round(prec, 4),
        "f1": round(f1, 4),
        "recall_por_classe": {
            k: round(por_classe[k] / total_classe[k], 4)
            for k in sorted(total_classe)
        },
        "vazamento_char": round(1 - chars_ouro_cobertos / chars_ouro, 4)
        if chars_ouro else None,
        "vazamento_char_juris": round(
            1 - chars_ouro_juris_cobertos / chars_ouro_juris, 4)
        if chars_ouro_juris else None,
        "vazamento_doc": round(docs_vazando / n_docs, 4) if n_docs else None,
        "docs_contaminados": round(docs_contaminados / n_docs, 4) if n_docs else None,
        "overmask_char": round(chars_fora_do_ouro / chars_doc, 5) if chars_doc else None,
        "fracao_texto_removido": round(chars_mascarados / chars_doc, 5)
        if chars_doc else None,
        "spans_sem_ouro_nenhum": spans_sem_ouro,
        "_achados": achados,
        "_perdidos": perdidos,
    }


# ---------------------------------------------------------------------------
# Carga: o cache de probabilidades, gerado em CPU
# ---------------------------------------------------------------------------


def pasta_do_cache(checkpoint: str, parte: str) -> Path:
    return CACHE / f"{checkpoint}__BRACIS_{parte}"


def gerar_cache(checkpoint: str, parte: str, *, lote: int = 4,
                max_len: int = 512) -> Path:
    """Inferência em **CPU** sobre os documentos da parte, gravando o vetor
    completo de probabilidades por token (D-08).

    Nada aqui treina: `inference_mode`, pesos carregados de disco, e o
    processo nunca chama `.cuda()`. São 13 documentos de ~3,5 KB — a passada
    inteira custa segundos, e o que ela grava faz toda a varredura de τ ser
    aritmética sobre arquivo.

    Os packets são montados **só** com os documentos da parte. Isso não é
    economia: é o lacre. Se a lista viesse de `documentos()`, os acórdãos da
    metade lacrada passariam pelo modelo, e um cache com probabilidades da
    metade lacrada é material lacrado gravado em disco esperando ser lido.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from tagger.avaliacao.cache_inferencia import (
        DocumentoCache, JanelaBruta, escrever_cache, hash_checkpoint,
        hash_config,
    )
    from tagger.avaliacao.supervisao_parcial import _espaco_do_checkpoint
    from tagger.esquema import TeachingPacket
    from tagger.modelo.dados import Colador, Config, DatasetTagger
    from tagger.modelo.treinar import MODELOS

    caminho = Path(checkpoint)
    if not caminho.exists():
        caminho = MODELOS / checkpoint
    espaco = _espaco_do_checkpoint(caminho)
    docs = sorted(documentos_da_parte(parte) or [])

    packets = [
        TeachingPacket(packet_id=d, doc_id=d, tribunal="BRACIS",
                       texto=texto_do_documento(d))
        for d in docs
    ]
    tok = AutoTokenizer.from_pretrained(caminho)
    modelo = AutoModelForTokenClassification.from_pretrained(caminho).eval()
    cfg = Config(max_len=max_len, espaco=espaco)
    conjunto = DatasetTagger(packets, tok, cfg)
    carregador = DataLoader(conjunto, batch_size=lote, shuffle=False,
                            collate_fn=Colador(tok))

    janelas: list[JanelaBruta] = []
    idx = 0
    with torch.inference_mode():
        for entrada in carregador:
            logits = modelo(input_ids=entrada["input_ids"],
                            attention_mask=entrada["attention_mask"]).logits
            p = torch.softmax(logits.float(), dim=-1).numpy()
            att = entrada["attention_mask"].numpy()
            for j in range(len(p)):
                e = conjunto.exemplos[idx]
                idx += 1
                n = len(e["offsets"])
                janelas.append(JanelaBruta(
                    packet_id=e["packet_id"], fatia=e["fatia"],
                    deslocamento=e["deslocamento"],
                    offsets=[tuple(o) for o in e["offsets"]],
                    input_ids=list(e["input_ids"]),
                    atencao=[int(x) for x in att[j][:n]],
                    valores=np.ascontiguousarray(p[j][:n], dtype=np.float32),
                    # `com_ouro=False`: o gabarito do BRACIS não está escrito
                    # na nossa ontologia, e gravar `O` para tudo produziria um
                    # arquivo indistinguível de um gabarito que afirma "não há
                    # citação em lugar nenhum".
                    ouro=None,
                ))

    destino = pasta_do_cache(caminho.name, parte)
    return escrever_cache(
        destino,
        [DocumentoCache(packet_id=p.packet_id, doc_id=p.doc_id,
                        tribunal=p.tribunal, texto=p.texto, spans=[])
         for p in packets],
        janelas, espaco=espaco, hash_ckpt=hash_checkpoint(caminho),
        hash_cfg=hash_config(cfg), checkpoint=caminho.name,
        config={"max_len": max_len, "dispositivo": "cpu", "parte": parte},
    )


def _tokens_por_janela(cache) -> dict[str, dict[int, list]]:
    """Os tokens **sem** desduplicar, agrupados pela janela que os produziu."""
    from tagger.avaliacao.cache_inferencia import Token

    z = cache.npz
    probs = z["valores"]
    p_o = probs[:, 0]
    melhor = probs[:, 1:].max(axis=1)
    arg = probs.argmax(axis=1)
    doc_do_token = z["janela_doc"][z["janela_de"]]
    docs = cache.documentos
    fora: dict[str, dict[int, list]] = {d.packet_id: {} for d in docs}
    for k in range(len(z["car_ini"])):
        w = int(z["janela_de"][k])
        fora[docs[doc_do_token[k]].packet_id].setdefault(w, []).append(Token(
            a=int(z["car_ini"][k]), b=int(z["car_fim"][k]),
            m_cit=float(melhor[k] - p_o[k]), m_mask=float(1.0 - p_o[k]),
            arg=int(arg[k]), arg_nao_o=0, p_arg=float(probs[k].max()),
            p_o=float(p_o[k]),
        ))
    return fora


def carregar_previsoes(checkpoint: str, parte: str,
                       decodificador: str = "desduplica") -> dict[str, dict]:
    """`{doc: {"crus": [Span], "escore_de": {(a,b): m_mask}}}`, tudo do cache.

    DOIS DECODIFICADORES, PORQUE ELES NÃO DÃO O MESMO NÚMERO
    --------------------------------------------------------
    Um documento de 3,5 KB vira ~4 janelas de 512 tokens com metade de
    sobreposição, então quase todo token é previsto **quatro vezes**, em
    quatro contextos diferentes.

    ``desduplica``  a política documentada do cache: cada token fica com a
                    ocorrência mais central na sua janela, que é onde ele tem
                    mais contexto dos dois lados. Um token, uma resposta.
    ``concatena``   o que `prever_conjunto` faz hoje: decodifica cada janela
                    sozinha e junta os spans de todas. Se **qualquer** janela
                    acertou, o span existe.

    A diferença não é cosmética: medida na metade AJUSTE, `concatena` dá
    recall 0,6354 e `desduplica` dá 0,5729 — seis citações. Ou seja, o
    0,6354 já publicado é o de um ensemble implícito sobre janelas
    sobrepostas, não o da resposta do modelo. O padrão aqui é `desduplica`,
    porque é a única que tem uma probabilidade por token (o gate de confiança
    não é definível quando o mesmo token tem quatro `p(O)` diferentes), e
    porque é a que o congelamento pode fixar sem ambiguidade.
    """
    from tagger.avaliacao.cache_inferencia import ler_cache
    from tagger.avaliacao.limiares import spans_argmax

    pasta = pasta_do_cache(checkpoint, parte)
    if not (pasta / "manifesto.json").exists():
        gerar_cache(checkpoint, parte)
    cache = ler_cache(pasta)
    espaco = cache.espaco
    fora: dict[str, dict] = {}
    por_janela = _tokens_por_janela(cache) if decodificador == "concatena" else {}

    for doc, tokens in cache.pares():
        if decodificador == "concatena":
            crus = []
            for w in sorted(por_janela[doc.packet_id]):
                jt = sorted(por_janela[doc.packet_id][w], key=lambda t: (t.a, t.b))
                crus += [s for s, _ in spans_argmax(doc.texto, jt, espaco)]
        elif decodificador == "desduplica":
            crus = [s for s, _ in spans_argmax(doc.texto, tokens, espaco)]
        else:
            raise ValueError(f"decodificador desconhecido: {decodificador}")
        escore: dict[tuple[int, int], float] = {}
        for s in crus:
            dentro = [t for t in tokens if t.a < s.fim and s.inicio < t.b]
            if dentro:
                escore[(s.inicio, s.fim)] = sum(t.m_mask for t in dentro) / len(dentro)
        fora[doc.packet_id] = {"crus": crus, "escore_de": escore}
    return fora


def montar(checkpoint: str = CHECKPOINT, parte: str = "ajuste",
           decodificador: str = "desduplica") -> list[dict]:
    """Ouro, texto e os dois detectores, por documento — a entrada de tudo."""
    docs = documentos_da_parte(parte)
    if docs is None:
        raise ValueError("parte 'tudo' misturaria a metade lacrada")
    ouro_todo = [c for c in carregar() if c.documento_id in docs]
    por_doc: dict[str, list] = collections.defaultdict(list)
    for c in ouro_todo:
        por_doc[c.documento_id].append(c)

    prev = carregar_previsoes(checkpoint, parte, decodificador)
    dados = []
    for doc in sorted(por_doc):
        texto = texto_do_documento(doc)
        p = prev.get(doc, {"crus": [], "escore_de": {}})
        dados.append({
            "doc": doc,
            "texto": texto,
            "ouro": sorted(por_doc[doc], key=lambda c: c.inicio),
            "regras": spans_das_regras(texto),
            "regras_sumula_juris": spans_das_regras(
                texto, sumula_e_jurisprudencia=True),
            "transformer": spans_do_transformer(texto, p["crus"], p["escore_de"]),
            # Os spans **antes** do alinhamento. `erros.py` precisa deles para
            # a categoria `subtoken_quebrado`: depois de `costurar`, o
            # estilhaço já foi consertado e a evidência de que ele existiu
            # desapareceu.
            "crus": p["crus"],
        })
    return dados


def diagnostico_sumula(dados: list[dict]) -> dict:
    """O teste que refuta "o transformer detecta o que as regras não detectam".

    Os cinco spans exclusivos do transformer na metade AJUSTE são **cinco
    súmulas**. As regras acham as cinco, com IoU = 1,000 — borda perfeita.
    O casamento falha por taxonomia: `extrair.py` casa a súmula em
    `RX_SUMULA` e a arquiva como `familia = normativa`, o `_FAMILIA` deste
    módulo traduz `normativa -> lei`, e o anotador humano responde
    `tipo = jurisprudencia`. Não é detecção: é **uma decisão taxonômica**, e
    ela é a única coisa que a união estava comprando.

    A cadeia inteira está fora deste arquivo menos o último elo, e é por isso
    que o conserto não se faz aqui: mudar `_FAMILIA` mudaria o número da linha
    de base publicada sem que `extrair.py` tivesse mudado de opinião.

    O teste troca só o `tipo` das súmulas nas regras e mede de novo, com o
    transformer fora. Se a hipótese estiver certa, `RULES` sozinho alcança ou
    passa a `UNION` sem nenhum span novo e sem nenhum falso positivo novo. Se
    estiver errada, o recall não se move e o transformer estava mesmo
    detectando algo.

    O teste é seguro por construção neste gabarito: das 96 citações da metade
    AJUSTE, as 18 de `tipo = lei` são todas artigo/dispositivo e nenhuma é
    súmula, e as 6 súmulas são todas `tipo = jurisprudencia`. Não há linha
    que a troca possa quebrar — o que também diz que o gabarito humano é
    inequívoco nesse ponto, e portanto a discordância é nossa.
    """
    trocado = [{**d, "regras": d["regras_sumula_juris"]} for d in dados]
    r = medir_politica(trocado, "RULES")
    u = medir_politica(trocado, "UNION")
    return {
        "o_que_muda": "só o `tipo` das súmulas nas regras (lei -> jurisprudencia); "
                      "nenhum span é criado, movido ou removido",
        "RULES(súmula=juris)": {k: v for k, v in r.items() if not k.startswith("_")},
        "UNION(súmula=juris)": {k: v for k, v in u.items() if not k.startswith("_")},
    }


# ---------------------------------------------------------------------------
# O que exatamente o transformer acrescenta às regras
# ---------------------------------------------------------------------------


def _melhor_sobreposto(c, spans: list[Deteccao]) -> tuple[Deteccao | None, float]:
    """O span que mais cobre a citação de ouro, e o IoU. Desempate por posição."""
    melhor, valor = None, 0.0
    for s in sorted(spans, key=lambda s: (s.inicio, s.fim)):
        v = iou((c.inicio, c.fim), (s.inicio, s.fim))
        if v > valor:
            melhor, valor = s, v
    return melhor, valor


def _veredito(c, r: Deteccao | None, v: float) -> str:
    """Por que as regras não levaram o crédito desta citação.

    A distinção que interessa é uma só: **as regras acharam o texto?** Se
    acharam com a borda certa e perderam o crédito por causa do `tipo`, o que
    o transformer acrescentou não foi detecção — foi um voto taxonômico, e
    isso se conserta na tabela de classes, não com um segundo modelo.
    """
    if r is None or v == 0.0:
        return "nao_detectado"          # as regras não marcaram nada ali
    if v < 0.5:
        return "fronteira"              # marcaram, mas a borda não casa
    if r.tipo != c.tipo:
        return "taxonomia"              # borda certa, `tipo` divergente
    return "casamento_um_para_um"       # borda e tipo certos: outra citação levou o par


def caracterizar_exclusivos(dados: list[dict]) -> dict:
    """As citações que só o transformer acha, uma a uma, com o motivo.

    É a pergunta "o que exatamente o transformer acrescenta às regras?", e
    respondê-la com um número (`+5 citações`) esconde a resposta. As cinco
    precisam ser lidas: se as regras marcaram o mesmo texto com a mesma borda
    e perderam por `tipo`, o ganho da união é **taxonômico**, e a união é a
    forma cara de consertar uma linha da tabela de classes.

    Vão junto as citações que ninguém acha, pelo motivo simétrico: elas dizem
    onde nenhum dos dois braços tem o que oferecer, e é lá que a anotação
    humana (D-23) é o único caminho.
    """
    from extrair import RX_SUMULA

    base = {n: medir_politica(dados, n) for n in ("RULES", "TRANSFORMER")}
    so_transf = base["TRANSFORMER"]["_achados"] - base["RULES"]["_achados"]
    todos = {(c.documento_id, c.citacao_id) for d in dados for c in d["ouro"]}
    ninguem = todos - base["RULES"]["_achados"] - base["TRANSFORMER"]["_achados"]

    def _fichas(alvo: set) -> list[dict]:
        fora = []
        for d in dados:
            for c in d["ouro"]:
                if (c.documento_id, c.citacao_id) not in alvo:
                    continue
                r, vr = _melhor_sobreposto(c, d["regras"])
                t, vt = _melhor_sobreposto(c, d["transformer"])
                fora.append({
                    "id": f"{c.documento_id}/{c.citacao_id}",
                    "trecho_de_ouro": c.trecho,
                    "tipo_de_ouro": c.tipo,
                    "classe_de_ouro": c.classificacao,
                    "e_sumula": bool(RX_SUMULA.search(c.trecho)),
                    "regras": None if r is None else {
                        "trecho": r.texto, "tipo": r.tipo, "rotulo": r.rotulo,
                        "iou": round(vr, 4),
                    },
                    "transformer": None if t is None else {
                        "trecho": t.texto, "tipo": t.tipo, "rotulo": t.rotulo,
                        "iou": round(vt, 4), "escore": t.escore,
                    },
                    "veredito": _veredito(c, r, vr),
                })
        return sorted(fora, key=lambda f: f["id"])

    fichas = _fichas(so_transf)
    orfas = _fichas(ninguem)
    vereditos = collections.Counter(f["veredito"] for f in fichas)
    # `so_transf ∪ ninguem` é, por definição, o conjunto de falsos negativos
    # das regras: toda citação que as regras perdem ou o transformer acha, ou
    # ninguém acha. Categorizá-lo inteiro responde a pergunta simétrica —
    # "onde as regras perdem?" — sem uma segunda passada.
    todos_fn = collections.Counter(f["veredito"] for f in (*fichas, *orfas))
    return {
        "pergunta": "o que exatamente o transformer acrescenta às regras?",
        "n_exclusivos_do_transformer": len(fichas),
        "vereditos": dict(vereditos),
        "vereditos_de_todos_os_fn_das_regras": dict(todos_fn),
        "n_fn_das_regras": len(fichas) + len(orfas),
        "quantos_sao_sumula": sum(f["e_sumula"] for f in fichas),
        "quantos_com_borda_perfeita_nas_regras": sum(
            1 for f in fichas
            if f["regras"] and f["regras"]["iou"] == 1.0),
        "resposta": _resposta(fichas, vereditos),
        "exclusivos_do_transformer": fichas,
        "n_que_ninguem_acha": len(orfas),
        "que_ninguem_acha": orfas,
    }


def _resposta(fichas: list[dict], vereditos: collections.Counter) -> str:
    """A frase que a caracterização autoriza — e só ela."""
    if not fichas:
        return "o transformer não acrescenta nenhuma citação às regras"
    if vereditos.get("taxonomia") == len(fichas):
        forma = ("súmulas" if all(f["e_sumula"] for f in fichas)
                 else "citações")
        return (f"nenhuma detecção nova: as {len(fichas)} são {forma} que as "
                f"regras já marcam, e que perdem o crédito só porque "
                f"`extrair.py` as arquiva como `familia = normativa` (que "
                f"vira `tipo = lei`) onde o anotador humano responde "
                f"`tipo = jurisprudencia`. O que a união compra é um voto de "
                f"taxonomia, não um detector")
    return (f"{vereditos.get('nao_detectado', 0)} detecções de fato novas, "
            f"{vereditos.get('fronteira', 0)} consertos de fronteira e "
            f"{vereditos.get('taxonomia', 0)} discordâncias de taxonomia")


# ---------------------------------------------------------------------------
# A tabela
# ---------------------------------------------------------------------------


def _matriz_de_erros(medidas: dict[str, dict]) -> dict:
    """Quem erra junto com quem — e quanto disso o acaso já daria.

    `razao_sobre_o_acaso` = observado / (|A|·|B|/N). Sem ela, duas políticas
    com muitos erros parecem "errar nas mesmas coisas" só porque quase tudo
    está nos dois conjuntos. Razão ≈ 1 significa erros independentes, e aí a
    palavra "compartilhado" não descreve nada.
    """
    nomes = list(medidas)
    n = max((m["vp"] + m["fn"]) for m in medidas.values())
    fora: dict[str, dict] = {}
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            ea, eb = medidas[a]["_perdidos"], medidas[b]["_perdidos"]
            inter = ea & eb
            uniao = ea | eb
            esperado = len(ea) * len(eb) / n if n else 0.0
            fora[f"{a} x {b}"] = {
                "erros_a": len(ea), "erros_b": len(eb),
                "erros_compartilhados": len(inter),
                "jaccard": round(len(inter) / len(uniao), 4) if uniao else None,
                "esperado_sob_independencia": round(esperado, 2),
                "razao_sobre_o_acaso": round(len(inter) / esperado, 3)
                if esperado else None,
            }
    return fora


def _exclusivos(medidas: dict[str, dict]) -> dict[str, int]:
    """Citações que só esta política acha — entre as políticas da tabela.

    Esta coluna dá **zero em todas as linhas**, e o zero é o resultado, não um
    defeito: `UNION` contém a saída de todas as outras cinco, então nenhuma
    delas encontra uma citação que `UNION` perca. É a forma mais curta de
    dizer que a união domina em recall — e não diz nada sobre F1, que é onde a
    tabela se decide. Quem acrescenta o quê está em
    `caracterizar_exclusivos`, que compara os **detectores**, não as políticas.
    """
    fora = {}
    for nome, m in medidas.items():
        outros: set = set()
        for o, mo in medidas.items():
            if o != nome:
                outros |= mo["_achados"]
        fora[nome] = len(m["_achados"] - outros)
    return fora


def tabela(checkpoint: str = CHECKPOINT, parte: str = "ajuste",
           decodificador: str = "desduplica") -> dict:
    dados = montar(checkpoint, parte, decodificador)

    # A varredura de τ é declarada inteira; o τ escolhido é o que maximiza F1
    # na metade AJUSTE, e dizer isso é parte do resultado.
    varredura = [medir_politica(dados, "RULES+CONF", t) for t in GRADE_TAU]
    melhor = max(varredura, key=lambda r: (r["f1"], -r["tau"]))
    tau = melhor["tau"]

    medidas = {}
    for p in POLITICAS:
        medidas[p] = medir_politica(dados, p, tau if p == "RULES+CONF" else 0.0)

    # Os detectores crus, para a contagem de exclusivos que já estava publicada.
    base = {n: medir_politica(dados, n) for n in ("RULES", "TRANSFORMER")}
    so_regras = base["RULES"]["_achados"] - base["TRANSFORMER"]["_achados"]
    so_transf = base["TRANSFORMER"]["_achados"] - base["RULES"]["_achados"]
    ninguem = ({(c.documento_id, c.citacao_id) for d in dados for c in d["ouro"]}
               - base["RULES"]["_achados"] - base["TRANSFORMER"]["_achados"])

    exclusivos = _exclusivos(medidas)
    matriz = _matriz_de_erros(medidas)
    saida_varredura = [{k: v for k, v in r.items() if not k.startswith("_")}
                       for r in varredura]

    saida = {
        "parte": parte,
        "checkpoint": checkpoint,
        "decodificador": decodificador,
        "ouro": "humano (JusBrasil / BRACIS)",
        "n_documentos": len(dados),
        "n_citacoes": sum(len(d["ouro"]) for d in dados),
        "tau_escolhido_na_metade_ajuste": tau,
        "varredura_tau": saida_varredura,
        "politicas": {
            p: {**{k: v for k, v in m.items() if not k.startswith("_")},
                "exclusivos_entre_as_politicas": exclusivos[p]}
            for p, m in medidas.items()
        },
        "detectores_crus": {
            "so_regras": len(so_regras),
            "so_transformer": len(so_transf),
            "ninguem": len(ninguem),
            "ids_so_transformer": sorted(f"{d}/{c}" for d, c in so_transf),
            "ids_ninguem": sorted(f"{d}/{c}" for d, c in ninguem),
        },
        "erros_compartilhados": matriz,
        "caracterizacao_dos_exclusivos": caracterizar_exclusivos(dados),
        "diagnostico_sumula": diagnostico_sumula(dados),
        "leitura": _leitura(medidas, saida_varredura, tau),
    }
    return saida


def _leitura(medidas: dict[str, dict], varredura: list[dict], tau: float) -> dict:
    """Qual política ganha, por quanto, e se a diferença é de uma citação.

    Com 96 citações, uma citação vale 0,0104 de recall. Uma tabela em que o
    primeiro e o segundo colocado diferem por menos do que isso não elegeu
    ninguém, e escrever "X vence" nesse caso é ler ruído. O pré-registro
    `EXP-ENSEMBLE-BRACIS` fixou essa margem antes de a tabela existir.

    O segundo colocado é o melhor **entre as políticas que produzem uma saída
    diferente da campeã**. `RULES+CONF` no τ ótimo emite exatamente os spans
    de `RULES` — comparar as duas mediria a distância de uma política a si
    mesma e reportaria vantagem 0,0000 como se fosse empate técnico entre
    ideias distintas.
    """
    n = max(m["vp"] + m["fn"] for m in medidas.values())
    margem = 1 / n if n else 0.0
    ordem = sorted(medidas.items(), key=lambda kv: (-kv[1]["f1"], kv[0]))
    p1, m1 = ordem[0]
    assinatura = (m1["vp"], m1["fp"], m1["fn"], m1["n_spans_emitidos"])
    distintas = [(p, m) for p, m in ordem[1:]
                 if (m["vp"], m["fp"], m["fn"], m["n_spans_emitidos"]) != assinatura]
    p2, m2 = distintas[0] if distintas else (None, None)
    alias = [p for p, m in ordem[1:]
             if (m["vp"], m["fp"], m["fn"], m["n_spans_emitidos"]) == assinatura]

    # O gate de confiança: em que τ ele deixa de deixar o transformer entrar.
    # Se o τ ótimo é o que zera o transformer, o gate não separou os spans bons
    # dos ruins — ele desligou o braço inteiro, e isso é um resultado.
    spans_rules = medidas["RULES"]["n_spans_emitidos"]
    gate_desliga = any(r["tau"] == tau and r["n_spans_emitidos"] == spans_rules
                       for r in varredura)
    melhor_conf_com_transformer = max(
        (r for r in varredura if r["n_spans_emitidos"] > spans_rules),
        key=lambda r: r["f1"], default=None)

    return {
        "campeao_em_f1": p1,
        "f1": m1["f1"],
        "segundo_distinto": p2,
        "f1_do_segundo": m2["f1"] if m2 else None,
        "vantagem": round(m1["f1"] - m2["f1"], 4) if m2 else None,
        "empatam_por_construcao": alias,
        "uma_citacao_vale": round(margem, 4),
        "vantagem_maior_que_uma_citacao": (
            (m1["f1"] - m2["f1"]) > margem if m2 else None),
        "campeao_em_recall": max(medidas, key=lambda p: medidas[p]["recall"]),
        "gate_de_confianca": {
            "tau_otimo": tau,
            "no_tau_otimo_o_transformer_fica_de_fora": gate_desliga,
            "melhor_f1_com_o_transformer_ligado": (
                melhor_conf_com_transformer["f1"]
                if melhor_conf_com_transformer else None),
            "no_tau": (melhor_conf_com_transformer["tau"]
                       if melhor_conf_com_transformer else None),
        },
    }


# ---------------------------------------------------------------------------
# A tabela antiga (recall de união), preservada
# ---------------------------------------------------------------------------


def medir(checkpoint: str = CHECKPOINT, parte: str = "ajuste",
          decodificador: str = "desduplica") -> dict:
    """Recall de união — o número publicado antes, recalculado do mesmo dado.

    Fica porque é o que `uniao_ajuste.json` guarda, e uma tabela nova que não
    reproduz a antiga é uma tabela que mudou duas coisas ao mesmo tempo.
    """
    dados = montar(checkpoint, parte, decodificador)
    nomes = ["regras", "transformer"]
    achou = {n: collections.Counter() for n in [*nomes, "uniao"]}
    total: collections.Counter = collections.Counter()
    so_de: collections.Counter = collections.Counter()
    n_spans: collections.Counter = collections.Counter()

    for d in dados:
        conj = {"regras": d["regras"], "transformer": d["transformer"]}
        for n, s in conj.items():
            n_spans[n] += len(s)
        for c in d["ouro"]:
            k = c.classificacao
            total[k] += 1
            total["TOTAL"] += 1
            quem = [n for n in nomes
                    if any(s.tipo == c.tipo
                           and iou((c.inicio, c.fim), (s.inicio, s.fim)) >= 0.5
                           for s in conj[n])]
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
        "n_citacoes": total["TOTAL"], "n_documentos": len(dados),
        "recall": {
            n: {k: round(achou[n][k] / total[k], 4) for k in sorted(total)}
            for n in [*nomes, "uniao"]},
        "exclusivos": dict(so_de),
        "spans_produzidos": dict(n_spans),
    }


_COLS = ("recall", "precisao_contra_gabarito_nao_exaustivo", "f1",
         "vazamento_char", "vazamento_doc", "overmask_char",
         "spans_sem_ouro_nenhum", "exclusivos_entre_as_politicas")


def _linha(nome: str, m: dict) -> str:
    vals = []
    for c in _COLS:
        v = m.get(c)
        vals.append(f"{v:>10.4f}" if isinstance(v, float)
                    else f"{v:>10}" if v is not None else f"{'-':>10}")
    return f"{nome:<20}" + "".join(vals)


def _imprimir(r: dict) -> None:
    cab = ("politica", "rec", "prec", "F1", "L_char", "L_doc", "overmask",
           "FP_span", "excl")
    print(f"ouro: {r['ouro']}   parte: {r['parte']}   "
          f"{r['n_citacoes']} citações em {r['n_documentos']} documentos")
    print(f"decodificador: {r['decodificador']}   "
          f"τ escolhido na metade AJUSTE: {r['tau_escolhido_na_metade_ajuste']}")
    print()
    print(f"{cab[0]:<20}" + "".join(f"{c:>10}" for c in cab[1:]))
    for p in POLITICAS:
        print(_linha(p, r["politicas"][p]))
    print("-" * 100)
    print("DIAGNÓSTICO (não é política; só troca o `tipo` da súmula nas regras)")
    for nome, m in r["diagnostico_sumula"].items():
        if isinstance(m, dict):
            print(_linha(nome, m))

    print("-" * 100)
    c = r["caracterizacao_dos_exclusivos"]
    print(f"OS {c['n_exclusivos_do_transformer']} EXCLUSIVOS DO TRANSFORMER "
          f"— {c['quantos_sao_sumula']} súmulas, "
          f"{c['quantos_com_borda_perfeita_nas_regras']} com borda perfeita "
          f"nas regras")
    for f in c["exclusivos_do_transformer"]:
        reg = f["regras"]
        print(f"  {f['id']:<18} {f['veredito']:<22} ouro[{f['tipo_de_ouro']}] "
              f"{f['trecho_de_ouro']!r}")
        if reg:
            print(f"  {'':<18} regras[{reg['tipo']}/{reg['rotulo']}] "
                  f"IoU={reg['iou']:.4f} {reg['trecho']!r}")
    print(f"  -> {c['resposta']}")
    if c["que_ninguem_acha"]:
        print(f"\n  {c['n_que_ninguem_acha']} que ninguém acha:")
        for f in c["que_ninguem_acha"]:
            print(f"  {f['id']:<18} {f['veredito']:<22} ouro[{f['tipo_de_ouro']}]"
                  f" {f['trecho_de_ouro']!r}")

    print("-" * 100)
    l = r["leitura"]
    print(f"CAMPEÃO EM F1: {l['campeao_em_f1']} ({l['f1']:.4f}) sobre "
          f"{l['segundo_distinto']} ({l['f1_do_segundo']:.4f}); vantagem "
          f"{l['vantagem']:.4f}, e uma citação vale {l['uma_citacao_vale']:.4f} "
          f"— {'decide' if l['vantagem_maior_que_uma_citacao'] else 'NÃO decide'}")
    if l["empatam_por_construcao"]:
        print(f"  emitem exatamente a mesma saída do campeão: "
              f"{', '.join(l['empatam_por_construcao'])}")
    g = l["gate_de_confianca"]
    print(f"  gate de confiança: τ ótimo = {g['tau_otimo']}; "
          f"transformer fica de fora = "
          f"{g['no_tau_otimo_o_transformer_fica_de_fora']}; melhor F1 com ele "
          f"ligado = {g['melhor_f1_com_o_transformer_ligado']} (τ={g['no_tau']})")
    print(f"  campeão em recall: {l['campeao_em_recall']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--parte", default="ajuste", choices=["ajuste", "lacrado"])
    ap.add_argument("--politicas", action="store_true",
                    help="a tabela das seis políticas (padrão: só o recall)")
    ap.add_argument("--decodificador", default="desduplica",
                    choices=["desduplica", "concatena"],
                    help="como resolver o token previsto em várias janelas")
    ap.add_argument("--abrir-lacrado-uma-unica-vez", action="store_true",
                    help="exigido para --parte lacrado; ver D-20")
    a = ap.parse_args()

    if a.parte == "lacrado" and not a.abrir_lacrado_uma_unica_vez:
        print("A metade LACRADA só se abre uma vez, e depois do congelamento "
              "estar gravado (D-20). Se é mesmo a hora, repita com "
              "--abrir-lacrado-uma-unica-vez.")
        return 2

    sufixo = "" if a.decodificador == "desduplica" else f"_{a.decodificador}"
    if a.politicas:
        r = tabela(a.checkpoint, a.parte, a.decodificador)
        _imprimir(r)
        destino = LOGS / f"ensemble_bracis_{a.parte}{sufixo}.json"
    else:
        r = medir(a.checkpoint, a.parte, a.decodificador)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        destino = RAIZ_DESAFIO / f"uniao_{a.parte}{sufixo}.json"

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(r, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    print(f"\n-> {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
