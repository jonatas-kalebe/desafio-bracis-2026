"""Extração dos spans de citação — em codepoints Unicode, como a métrica exige.

TRÊS FAMÍLIAS, E ELAS PEDEM REGRAS DIFERENTES
---------------------------------------------
1. **Identificada** — traz número: ``Rcl 88.178/RS``, ``AREsp nº 1.996.496/RJ``,
   ``RR-1835-06.2010.5.15.0042``. Pode ser `real` ou `inventada`; só a base diz.
2. **Normativa** — ``art. 373, I, do CPC``, ``Súmula Vinculante 10``.
3. **Genérica** — ``julgado do STF proferido em 2024 pela relatoria de Dias
   Toffoli``. Não tem número, logo **nunca** é `real`: é `incompleta` por
   construção. É uma família pequena e muito templada, e vale 1/3 da macro-F1.

O QUE NÃO É CITAÇÃO — OS DISTRATORES
------------------------------------
O cabeçalho traz números que parecem citação e não são: o número dos autos do
**próprio** documento, protocolo, inscrição na OAB, ``fls. 234/567``, valor da
causa. O enunciado é explícito: extraí-los conta como falso positivo.

A distinção que exige cuidado é o CNJ: o número dos autos **no cabeçalho** é
distrator; a referência a outro processo em formato CNJ **no corpo** é citação.
Por isso a supressão é por *zona* (cabeçalho) e por *rótulo* (``Processo nº``,
``OAB``, ``fls.``), nunca pelo formato do número — que é idêntico nos dois casos.

TOLERÂNCIA A RUÍDO
------------------
O nível 2 quebra o identificador no meio (``1.741. 784``, ``5.02. 0251``,
``nº\\n13.105``) e troca caracteres por confusão de OCR (``5úmula``). Os padrões
aqui aceitam espaço e quebra de linha **dentro** do número, porque o span
precisa cobrir o identificador inteiro: quem entrega meio número perde o IoU.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: Zona inicial onde o número dos autos do próprio documento costuma estar.
#: Medido nos 26 documentos: o cabeçalho é um bloco curto antes da primeira
#: linha em branco dupla, e nunca passa disto.
ZONA_CABECALHO = 700

#: Rótulos que marcam distrator EM QUALQUER POSIÇÃO. `Processo nº` no cabeçalho
#: é o número dos autos; `fls.` e `OAB` são sempre distratores.
_RX_DISTRATOR = re.compile(
    r"(?:processo|autos|protocolo|memorial|of[ií]cio|peti[cç][aã]o|"
    r"inscri[cç][aã]o|oab|fls?\.|folhas?|valor da causa|guia|"
    r"c[oó]digo de barras)\s*(?:n?[º°o]?\.?)?\s*$",
    re.IGNORECASE)

#: Classes processuais como aparecem nas citações. Ordem por comprimento no uso.
CLASSES = [
    "AgRg no AgRg", "EDcl nos EDcl", "EDcl no AgInt", "AgInt no AREsp",
    "AgRg no AREsp", "AgRg no REsp", "EDcl no AgRg", "EDcl no REsp",
    "Embargos de Declaração no Recurso em Mandado de Segurança",
    "Agravo Regimental no Agravo de Instrumento",
    "Suspensão de Liminar e de Sentença", "Agravo de Instrumento",
    "Recurso em Mandado de Segurança", "Suspensão de Liminar",
    "Recurso em Habeas Corpus", "Recurso Especial Eleitoral",
    "Agravo em Recurso Especial", "Recurso Extraordinário",
    "Habeas Corpus", "Recurso Especial", "Recurso Ordinário",
    "Mandado de Segurança", "Reclamação", "Apelação Criminal", "Apelação",
    "Embargos de Declaração", "Embargos Infringentes", "Agravo Regimental",
    "Agravo Interno", "Recurso de Revista", "Correição Parcial",
    "AgR-REspe", "AgR-RESPE", "REspe", "RESPE", "AREsp", "AgREsp", "AgInt",
    "AgRg", "AgARR", "EDcl", "RHC", "REsp", "RExt", "RMS", "RSE", "APL",
    "Rcl", "RCL", "ARR", "RR", "ED", "EI", "HC", "MS", "RE", "AI", "AG",
    "CP", "AR",
]
#: Abreviações com ponto que aparecem no nível 2. Cada uma custou uma citação
#: perdida no goldenset: `Ag. Int. No 7001184-…`, `AgRg no H.C. N° 891369`,
#: `Recl. n° 6G.838/BA`, `RE. n° 3.647.129-RS`, `R.Esp. n° 1.45g.779-MA`.
#: O ponto no meio da sigla não é ruído acidental — é a grafia forense normal,
#: e ignorá-la deixava fora justamente os documentos mais antigos.
_ABREV_RUIDO = (
    r"(?:Rec\.?\s*Esp\.?|R\.?\s*Esp\.?|Ag\.?\s*Reg\.?|Emb\.?\s*Decl\.?"
    r"|Ag\.?\s*Int\.?|H\.?\s*C\.?|Recl\.?|RE\.|AgREsp|R\.?\s*O\.?"
    r"|Ag\.?\s*Rg\.?|Emb\.?\s*Div\.?)"
)

def _flexivel(nome: str) -> str:
    """Nome de classe tolerante a quebra de linha e a perda de acento.

    ``re.escape`` deixaria o espaço literal, e aí ``AgInt no Recurso\\nEspecial``
    não casaria — o nível 2 quebra a linha no meio do nome da classe. Cada
    espaço vira ``\\s+``. As vogais aceitam as duas formas porque o ruído de OCR
    também come acento.
    """
    fora = {" ": r"\s+"}
    grupos = {"a": "[aAáÁãÃâÂ]", "e": "[eEéÉêÊ]", "i": "[iIíÍ]",
              "o": "[oOóÓõÕôÔ]", "u": "[uUúÚ]", "c": "[cCçÇ]"}
    saida = []
    for ch in nome:
        if ch in fora:
            saida.append(fora[ch])
        elif ch.lower() in grupos:
            saida.append(grupos[ch.lower()])
        else:
            saida.append(re.escape(ch))
    return "".join(saida)


_ALT_CLASSES = "|".join(sorted((_flexivel(c) for c in CLASSES),
                               key=len, reverse=True))

#: Número tolerante a ruído: dígitos com pontuação, espaço ou quebra de linha
#: no meio — é o que casa `1.741. 784` e `5.02.\n0251`.
#:
#: GULOSO de propósito. Com o quantificador preguiçoso (`{2,40}?`) o padrão
#: parava no menor casamento e TRUNCAVA o identificador: `APL
#: 7357951-18.2020.7.00.0000/RJ` saía como `APL 7357`. E span truncado não é só
#: um erro — é dois: perde a citação por IoU < 0,5 (recall) e ainda entrega um
#: falso positivo no lugar dela. Foi a causa de 20 dos 26 spans perdidos.
#: As letras entram porque o OCR do nível 2 as produz DENTRO do número:
#: `21737l8`, `1.528.4S5`, `1.45g.779`, `170076O`. Sem elas o padrão
#: parava na letra e entregava `RESP 21737` — span truncado, que perde a
#: citação por IoU e ainda gera um falso positivo no lugar dela.
#: A primeira e a última posição continuam exigindo dígito ou letra
#: confundível, nunca pontuação, para o span não vazar para a oração.
_OCR_DIG = r"lIiOoSsgqBbZz"
_NUM = rf"[\d{_OCR_DIG}][\d{_OCR_DIG}.\-\/\s]{{2,40}}[\d{_OCR_DIG}]"

#: Citação com classe explícita.
RX_COM_CLASSE = re.compile(
    rf"\b(?:{_ALT_CLASSES}|{_ABREV_RUIDO})"
    rf"(?:\s*(?:no|na|nos|nas|em|do|da)\s+(?:{_ALT_CLASSES}|{_ABREV_RUIDO}))*"
    rf"[\s\-]*(?:n?[º°oO]?\.?\s*)?({_NUM})"
    rf"(?:\s*[-/(]\s*([A-Z]{{2}})\s*\)?)?",
    re.IGNORECASE)

#: Identificador do TST, que vem colado: `TST-ED-E-ED-RR-41200-79.2011.5.21.0005`.
#: Cada campo CNJ tem largura conhecida. Isso permite aceitar confusoes OCR
#: dentro dos campos sem engolir a proxima secao (`.\n\nIII`).
_TST_CNJ_OCR = (
    rf"[\d{_OCR_DIG}]{{1,7}}\s*[-–]\s*[\d{_OCR_DIG}]{{2}}"
    rf"[.\s]*[\d{_OCR_DIG}]{{4}}[.\s]*[\d{_OCR_DIG}]"
    rf"[.\s]*[\d{_OCR_DIG}]{{2}}[.\s]*[\d{_OCR_DIG}]{{4}}"
)
RX_TST = re.compile(
    # Os espaços em volta do hífen são a grafia real: o goldenset traz
    # `TST- ED - E-ED-RR-41200-79.2011.5.21.0005`. Sem eles o padrão falhava
    # e sobrava só o `RR-41200-79...` do fim — span curto demais para casar
    # por IoU, ou seja, uma citação perdida **e** um falso positivo.
    rf"\bTST[\s\-]+(?:[A-Za-z]{{1,6}}[\s\-]+){{1,6}}"
    rf"(?:{_TST_CNJ_OCR}|\d[\d.\-\s]{{6,40}}\d)",
    re.IGNORECASE)

#: CNJ solto, sem classe antes.
RX_CNJ = re.compile(
    r"\b\d{3,7}[-\s]*\d{2}[.\s]*\d{4}[-\s.]*\d[.\s]*\d{2}[.\s]*\d{3,4}"
    r"(?:\s*[-/]\s*[A-Z]{2})?")

#: Súmula, com a confusão de OCR `5`↔`S` já embutida.
RX_SUMULA = re.compile(
    # `Súm. 166 do TSE` e `5úmula 211 do STJ` estão no goldenset de nível 2:
    # a forma abreviada e o `S` virado `5` pelo OCR. Exigir a palavra inteira
    # e bem grafada perdia as duas.
    r"\b(?:[S5][uú5]mula|S[uú5]m\.|Sum\.)\s*(?:Vinculante\s*)?"
    r"(?:n?[º°o]?\.?\s*)?\d{1,4}"
    r"(?:\s*d[oe]\s*(?:STF|STJ|TST|TSE|STM))?",
    re.IGNORECASE)

#: Tema de repercussão geral / repetitivo. Endereça o precedente tão bem
#: quanto um número de processo, e não havia padrão nenhum para ele — as
#: ocorrências do goldenset (`Temá 2.680 da repercussão geral`) eram perdidas
#: inteiras. O `[aá]` final é ruído de OCR, não concordância.
RX_TEMA = re.compile(
    # A vogal final aceita todo acento porque o ruído do nível 2 não respeita
    # ortografia: o goldenset traz `Temã 2.680`, com til. Escrever `[aá]` de
    # cabeça — o acento que faria sentido — deixava a citação de fora.
    r"\bTem[aáàâã]s?\s*(?:n?[º°o]?\.?\s*)?\d{1,3}(?:\.\d{3})*"
    r"(?:\s*d[ae]\s*repercuss[ãa]o\s*geral)?"
    r"(?:\s*/\s*(?:STF|STJ|TST|TSE|STM))?",
    re.IGNORECASE)

#: Artigo de lei, com o nome da lei quando vier logo depois.
RX_ARTIGO = re.compile(
    r"\bart(?:igo)?s?\.?\s*\d{1,3}(?:\.\d{3})*(?:\s*[º°o])?"
    # `§ 1º-A` mora entre o artigo e a lei: `art. 896, § 1º-A, da CLT`
    r"(?:\s*,?\s*§+\s*\d{1,3}\s*[º°o]?(?:\s*-\s*[A-Z])?)?"
    r"(?:\s*,\s*(?:inciso\s*)?[IVXLC]+)?"
    # Alínea SEMPRE com delimitador explícito — aspas ou parêntese. Aceitar a
    # letra solta fazia o padrão engolir o "d" de ", da Constituição" e cortar
    # o span em `art. 93, IX, d`, perdendo a citação por IoU.
    r"(?:\s*,\s*(?:al[ií]nea\s*)?(?:['‘’\"][a-z]['’\"]|\(?[a-z]\)))?"
    # O nome da lei atravessa a quebra de linha: `art 312 do Código\nde
    # Processo Penal` era cortado em `art 312 do Código`, o que perdia a
    # citação por IoU e ainda entregava um `real` no lugar errado.
    r"(?:\s*,?\s*d[aeo]s?\s+[^,;.]{2,60})?",
    re.IGNORECASE)

#: As formas genéricas — sem número, portanto nunca `real`.
#: O nome do relator, e **só** ele. A primeira versão terminava a citação
#: genérica com `[^.;]{0,60}`, que engolia a oração seguinte:
#: `Rcl de 2021, Rel.\nMin. Rosa Weber, no ponto em que afastou…` — span longo
#: demais, IoU abaixo de 0,5, e a citação contava como perdida **e** como
#: falso positivo. Nome próprio casa com maiúscula inicial ou caixa alta
#: inteira, porque o corpus tem as duas (`Rosa Weber`, `CARLOS AUGUSTO`).
_NOME_PROPRIO = (
    r"(?:[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’.]*"
    r"(?:\s+(?:d[aeo]s?\s+)?[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’.]*){0,4})"
)

#: O nome do tribunal por extenso, fechado. `[^.;]{0,45}` passava de
#: `Superior Tribunal de Justiça` e continuava pela oração adiante.
_TRIBUNAL_EXTENSO = (
    r"(?:Supremo\s+Tribunal\s+Federal"
    r"|Superior\s+Tribunal\s+(?:de\s+Justi[çc]a|Militar|do\s+Trabalho)"
    r"|Tribunal\s+Superior\s+(?:do\s+Trabalho|Eleitoral)"
    r"|tribunais\s+superiores)"
)

RX_GENERICA = re.compile(
    r"(?:"
    r"(?:julgado|precedente|ac[óo]rd[ãa]o|decis[ãa]o|entendimento)\s+"
    r"(?:d[oa]\s+)?(?:STF|STJ|TST|TSE|STM)[^.;]{0,90}?"
    r"(?:relatoria|Rel\.?\s*Min\.?|relator)\s*(?:de\s+)?" + _NOME_PROPRIO +
    r"|"
    r"(?:" + _ALT_CLASSES + r")\s+(?:d[oa]\s+(?:STF|STJ|TST|TSE|STM)\s*,?\s*)?"
    r"de\s+\d{4}\s*,\s*(?:Rel\.?\s*Min\.?|relatoria)\s*(?:de\s+)?" + _NOME_PROPRIO +
    r"|"
    r"artigo\s+correspondente\s+d[oa]\s+[^,;.\n]{3,60}"
    r"|"
    # `reiterados precedentes do Superior Tribunal de Justiça`: o desafio anota
    # isto como `incompleta` — identifica um tribunal e uma tese, sem chegar a
    # um julgado. O nome por extenso é obrigatório; a sigla sozinha
    # ("precedentes do STJ") não aparece anotada.
    r"(?:reiterados|sucessivos|in[úu]meros|diversos|v[áa]rios)\s+"
    r"(?:precedentes|julgados|ac[óo]rd[ãa]os)\s+d[oa]s?\s+" + _TRIBUNAL_EXTENSO +
    r")",
    re.IGNORECASE)

# NOTA sobre o que **saiu** daqui: o padrão `jurisprudência pacífica desta
# Corte` foi removido. Ele é jurisprudência genuína — e é `GENERIC_JURIS` na
# ontologia do tagger —, mas o desafio **não** a anota como citação: eram 5
# dos 6 falsos positivos, todos de `incompleta`. As duas tarefas discordam de
# propósito, e a diferença é do desafio, não do corpus.


@dataclass(frozen=True)
class Span:
    inicio: int
    fim: int
    trecho: str
    familia: str  # identificada | normativa | generica


def _sem_acento(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t)
                   if unicodedata.category(c) != "Mn")


def _e_distrator(texto: str, inicio: int) -> bool:
    """O que vem ANTES do número marca distrator?

    Olhar para trás é o único jeito honesto: o formato do número é idêntico no
    número dos autos e na citação a outro processo. O que difere é o rótulo.
    """
    antes = _sem_acento(texto[max(0, inicio - 40):inicio])
    return bool(_RX_DISTRATOR.search(antes))


def _mesclar(spans: list[Span]) -> list[Span]:
    """Resolve sobreposição preferindo o span MAIS LONGO.

    A métrica casa por IoU >= 0,5 e recusa predições que se sobreponham entre
    si, então entregar duas versões do mesmo identificador é erro garantido. O
    mais longo vence porque costuma ser o que inclui classe e UF — e é o que o
    gabarito anota.
    """
    ordenados = sorted(spans, key=lambda s: (-(s.fim - s.inicio), s.inicio))
    aceitos: list[Span] = []
    for s in ordenados:
        if any(not (s.fim <= a.inicio or s.inicio >= a.fim) for a in aceitos):
            continue
        aceitos.append(s)
    return sorted(aceitos, key=lambda s: s.inicio)


#: Espaços que não são o espaço normal. ` ` (não-separável) aparece no
#: goldenset em `RESP 21737l8`, `n° 3.647.129-RS` e `N° 66 152 (PR)`,
#: e como nenhum padrão de número o previa, a citação inteira era perdida.
#: A troca é **1:1 em caracteres**, então todo offset continua válido no texto
#: original — e é por isso que `trecho` continua sendo fatiado do original.
_ESPACOS_ESTRANHOS = str.maketrans({" ": " ", " ": " ", " ": " ",
                                    " ": " ", "﻿": " "})


def extrair(texto: str) -> list[Span]:
    """Todos os spans de citação do documento, sem sobreposição."""
    original = texto
    texto = texto.translate(_ESPACOS_ESTRANHOS)
    achados: list[Span] = []

    def juntar(m: re.Match, familia: str) -> None:
        i, f = m.start(), m.end()
        # apara pontuação e espaço nas bordas: o gabarito não os inclui
        while f > i and texto[f - 1] in " \t\n.,;:-":
            f -= 1
        while i < f and texto[i] in " \t\n":
            i += 1
        if f - i < 3:
            return
        # `trecho` sai do texto ORIGINAL: o validador do desafio confere
        # `texto[inicio:fim] == trecho`, e entregar a versão normalizada
        # reprovaria a submissão inteira por um espaço.
        achados.append(Span(i, f, original[i:f], familia))

    for m in RX_GENERICA.finditer(texto):
        juntar(m, "generica")
    for m in RX_SUMULA.finditer(texto):
        juntar(m, "normativa")
    for m in RX_TEMA.finditer(texto):
        juntar(m, "identificada")
    for m in RX_ARTIGO.finditer(texto):
        juntar(m, "normativa")
    for m in RX_TST.finditer(texto):
        # O distrator `Processo nº` NÃO se aplica aqui. Ele existe porque
        # `Processo nº <número>` costuma ser o número dos próprios autos — mas
        # `Processo nº TST-ED-E-ED-RR-…` traz a sigla de outro tribunal no
        # meio do identificador, e isso é justamente o que diz que a
        # referência é externa. Medido: a regra genérica descartava a citação
        # e sobrava só o `RR-41200-79…` do fim, curto demais para casar por
        # IoU — uma citação perdida e um falso positivo, do mesmo trecho.
        juntar(m, "identificada")
    for m in RX_COM_CLASSE.finditer(texto):
        if not _e_distrator(texto, m.start()):
            juntar(m, "identificada")
    for m in RX_CNJ.finditer(texto):
        # CNJ no cabeçalho é o número dos autos do próprio documento.
        if m.start() < ZONA_CABECALHO or _e_distrator(texto, m.start()):
            continue
        juntar(m, "identificada")

    return _mesclar(achados)
