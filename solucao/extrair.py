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
    r"c[oó]digo de barras)\s*(?:n?[º°o]?\.?)?\s*$"
    # `OAB/RO nº 19.847`: a UF da seccional colada no rótulo parece classe
    # (`RO` = Recurso Ordinário) e o número de inscrição viraria citação.
    r"|\boab\s*[/-]\s*$",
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
    # Classes processuais dos cinco tribunais da base que faltavam (tabela de
    # classes do CNJ/regimentos). Cada ausência fazia a citação sair só pelo
    # número — span curto, IoU < 0,5, perdida E falso positivo.
    "Embargos de Declaração Criminal", "Embargos Infringentes e de Nulidade",
    "Embargos de Divergência", "Conflito de Competência",
    "Recurso em Sentido Estrito", "Recurso Ordinário em Habeas Corpus",
    "Recurso Especial Eleitoral", "Agravo em Recurso Extraordinário",
    "Ação Cautelar", "Ação Penal", "Ação Direta de Inconstitucionalidade",
    "Arguição de Descumprimento de Preceito Fundamental", "Revisão Criminal",
    "Inquérito", "Petição", "Questão de Ordem", "Habeas Corpus Criminal",
    "Recurso Extraordinário com Agravo", "Prestação de Contas",
    "Ação Rescisória", "Agravo Interno Criminal", "Suspensão de Segurança",
    "Recurso de Revista com Agravo", "Agravo de Instrumento em Recurso de Revista",
    "Agravo em Recurso Especial Eleitoral", "Agravo",
    # CATÁLOGO DA BASE (24/09/2026): toda classe que aparece nos cabeçalhos dos
    # 996 acórdãos, e toda sigla lida pelos subagentes nos 681 registros
    # verificados (`neural/cobertura.py`). A fase final cita a MESMA base: classe
    # da base fora do catálogo é citação perdida por construção.
    "Recurso Ordinário Eleitoral", "Lista Tríplice", "Tutela Cautelar Antecedente",
    "Mandado de Segurança Cível", "Representação", "Ação de Investigação Judicial Eleitoral",
    "Recurso Contra Expedição de Diploma", "Conflito de Jurisdição",
    "Representação para Declaração de Indignidade/Incompatibilidade",
    "Representação p/ Declaração de Indignidade/Incompatibilidade",
    "Cautelar Inominada Criminal", "Pedido de Extensão", "Referendo",
    "Recurso Ordinário em Mandado de Segurança", "Recurso Ord. em Mandado de Segurança",
    "Recurso de Embargos", "Embargos",
    "AgR-segundo", "EDiv", "EDv", "LT", "CJ", "EIN", "RDIO", "Rep", "PExt", "AIJE", "RcED", "RCED",
    "PC", "MSCiv", "TutCautAnt", "ROEl", "RO-El",
    "AgR-REspe", "AgR-RESPE", "REspe", "RESPE", "AREsp", "AgREsp", "AgInt",
    "EAREsp", "EREsp", "AREspEl", "AREspe", "AgRg", "AgARR", "AgIn", "AgR", "EDcl",
    "AIRR", "RRAg", "SLS", "STA", "SS", "SL",
    "RHC", "REsp", "RExt", "RMS", "RSE", "APL", "ARE", "ADI", "ADPF", "Inq",
    "Pet", "RvC", "Rcl", "RCL", "ARR", "RR", "RO", "ED", "EI", "HC", "MS",
    "RE", "AI", "AG", "CC", "AC", "AP", "QO", "CP", "AR",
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
    # Além do acento, as trocas do OCR do nível 2 que o gabarito oficial mostra
    # DENTRO de citações: `e`→`c` (`Fedcral`, `profcrido`, `dc`) e `i`→`l`
    # (`Júnlor`). Sem elas, `Recurso em Habcas Corpus` perdia a classe.
    # `c`→`e` também (`Rel` por `Rcl`, `Espeeial`, `Deelaração`): é troca do OCR
    # do N2 oficial, simétrica à `e`→`c` que já estava aqui.
    grupos = {"a": "[aAáÁãÃâÂ]", "e": "[eEéÉêÊc]", "i": "[iIíÍl]",
              "o": "[oOóÓõÕôÔ]", "u": "[uUúÚüÜ]", "c": "[cCçÇe]"}
    saida = []
    for ch in nome:
        # A letra-base decide o grupo: `ã` de `Reclamação` precisa aceitar `a`
        # (o OCR come o til: `Reclamaçao`), não só a si mesma.
        base = unicodedata.normalize("NFD", ch)[0].lower()
        if ch in fora:
            saida.append(fora[ch])
        elif base in grupos:
            saida.append(grupos[base])
        else:
            saida.append(re.escape(ch))
    return "".join(saida)


def _ocr_flex(nome: str) -> str:
    """`_flexivel` + as trocas de CONSOANTE do OCR (`orieritação`, `Magria`,
    `Trabalbo`, `Vincularite`): m↔rn, n→ri, h→b, e os dígitos `0`/`1` no lugar de
    `o`/`i`. Só para palavras-âncora e nomes (tribunal, lei, relatoria) — nas
    ~100 classes o custo da alternância não se paga."""
    cons = {"m": "(?:[mM]|rn)", "n": "(?:[nN]|ri|rn)", "h": "[hHb]",
            "o": "[oOóÓõÕôÔ0]", "i": "[iIíÍl1]", "e": "[eEéÉêÊcF]"}
    saida, i = [], 0
    while i < len(nome):
        if nome.startswith("rn", i):
            # `rn` lido como `m`, ou o `n` lido como `ri` (`Interno` -> `Interrio`)
            saida.append("(?:m|r(?:[nN]|ri|rn))")
            i += 2
            continue
        base = unicodedata.normalize("NFD", nome[i])[0].lower()
        saida.append(cons.get(base) or _flexivel(nome[i]))
        i += 1
    return "".join(saida)


#: Nome de classe tolerante ao OCR do N2 oficial também nas CONSOANTES
#: (`Reclarnação`, `AgIrit`, `Fspecial`, `Rcclamação`): siglas de 1–3 letras
#: ficam exatas (tolerância nelas casaria prosa).
_ALT_CLASSES = "|".join(sorted(((_ocr_flex(c) if len(c) > 3 else _flexivel(c)) for c in CLASSES),
                               key=len, reverse=True))
#: Conectivo da cadeia de classes, com o `n` lido como `ri` (`AgIrit rio RMS`).
_CONECTIVO = r"(?:(?:n|ri|rn)[oa]s?|[ec]m|d[oa])"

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
#: A última posição não pode ser uma letra seguida de outra letra: uma letra de
#: OCR vale como dígito DENTRO do número (`21737l8`, `1.528.4S5`) ou colada no
#: fim dele (`170076O`), mas `/SP`, `/BA`, `/SC` são UF. Sem este guarda o
#: número terminava em `1.234.567/S`: a UF se perdia (e com ela a
#: desambiguação por UF no índice) e a borda saía um caractere curta.
#: Quebra de linha simples pode cair dentro do número (`5.02.\n0251`); linha em
#: BRANCO não — é fim de parágrafo. Sem essa trava, `…0001.\n\nIII. CONCLUSÃO`
#: virava número até o `III` (o `I` é letra de OCR).
#: A vírgula colada entre dígitos é o ponto de milhar lido pelo OCR (`64,115`);
#: com espaço depois (`REsp 123, 456`) continua sendo fronteira.
#: `·` é o ponto lido pelo OCR (`1.200·256`, `2024·7·00·0000`).
#: Letra de OCR na ÚLTIMA posição não vem depois de pontuação + espaço: ali ela
#: é a próxima frase (`…0182. O STF`), não um dígito (`0 0 2 B` continua número).
_NUM = (rf"[\d{_OCR_DIG}](?:[\d{_OCR_DIG}.·\-\/ \t\r]|,(?=\d)|\n(?![ \t\r]*\n)){{2,40}}"
        rf"(?:\d|(?<![.,;:]\s)(?<![.,;:]\s\s)[{_OCR_DIG}])(?![A-Za-zÀ-ÿ])")

#: Citação com classe explícita.
RX_COM_CLASSE = re.compile(
    # `Segundo Agravo Regimental no …`: o STF numera os agravos sucessivos.
    rf"\b(?:(?:Segund|Terceir|Quart)[oa]s?\s+)?(?:{_ALT_CLASSES}|{_ABREV_RUIDO})"
    # Encadeamento por preposição (`AgInt no REsp`) ou por hífen, que é a
    # grafia do TSE/STF (`AgR-AC`, `ED-AgR-REspe`, `AgR-RO`).
    rf"(?:(?:\s*{_CONECTIVO}\s+|\s*-\s*)(?:{_ALT_CLASSES}|{_ABREV_RUIDO}))*"
    # `nº` lido `riº`/`n*` pelo OCR
    rf"[\s\-]*(?:(?:n|ri|rn)?[º°oO*]?\.?\s*)?({_NUM})"
    # TSE antigo: número + CNJ entre parênteses (`REspe nº 36.038 (43342-43.2009.6.00.0000)`)
    rf"(?:\s*\(\s*{_NUM}\s*\))?"
    # `|` é a barra lida torta pelo OCR (`64,115| ba`).
    rf"(?:\s*[-/(|]\s*([A-Z]{{2}})\s*\)?)?",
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

#: O tribunal pela sigla OU pelo nome por extenso. O gabarito oficial usa a
#: sigla, mas a mesma citação escrita por extenso (`Súmula 443 do Superior
#: Tribunal de Justiça`, `precedente do Superior Tribunal Militar de 2019…`) é a
#: mesma referência — e cortá-la em `Súmula 443` perde o span por IoU.
TRIBUNAIS_POR_EXTENSO = {
    "Supremo Tribunal Federal": "STF", "Superior Tribunal de Justiça": "STJ",
    "Tribunal Superior do Trabalho": "TST", "Tribunal Superior Eleitoral": "TSE",
    "Superior Tribunal Militar": "STM",
}
_TRIBUNAL = ("(?:STF|STJ|TST|TSE|STM|"
             + "|".join(_ocr_flex(n) for n in TRIBUNAIS_POR_EXTENSO) + ")")

#: Súmula, com a confusão de OCR `5`↔`S` já embutida.
RX_SUMULA = re.compile(
    # `Súm. 166 do TSE` e `5úmula 211 do STJ` estão no goldenset de nível 2:
    # a forma abreviada e o `S` virado `5` pelo OCR. Exigir a palavra inteira
    # e bem grafada perdia as duas.
    rf"\b(?:[S5][uú5]mula|S[uú5]m\.|Sum\.)\s*(?:{_ocr_flex('Vinculante')}\s*)?"
    # OCR dentro do número da súmula (`Súmula 3O2`, `8S7`, `7g8`): sem isso o
    # span parava em `Súmula 3` — IoU < 0,5, perdida E falso positivo.
    r"(?:n?[º°o]?\.?\s*)?\d(?-i:[\dOIlSgBZ]){0,3}"
    rf"(?:\s*d[oe]\s*{_TRIBUNAL})?"
    # Forma por enunciado: `número 83 da Súmula do STJ`, `verbete nº 7 da
    # Súmula Vinculante`.
    r"|\b(?:enunciado|verbete|n[úu]mero)\s+(?:n[º°o]?\.?\s*)?\d{1,4}\s+da\s+"
    rf"S[úu]mula(?:\s+Vinculante)?(?:\s+d[oe]\s+{_TRIBUNAL})?"
    # `SV 10`: abreviação de Súmula Vinculante (maiúsculas, para não casar prosa).
    r"|(?-i:\bS\.?\s?V\.?)\s*(?:n[º°o]?\.?\s*)?\d{1,3}\b",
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

#: Nome de lei, na forma em que é citado. Tolerante às trocas de OCR do nível 2
#: (`Lel Complementar`, `Constituição Fedcral`) e à quebra de linha no meio do
#: nome (`Código\nde Processo Penal`). O número da lei atravessa o ponto de
#: milhar (`Lei nº 9.504/1997`).
_PALAVRA_MAIUSC = r"[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][\wÀ-ÿ]+"
#: Hifenização de fim de linha pode cair DENTRO do número (`10-\n.406/2002`).
_NUM_LEI = r"(?:n[º°o]?\.?\s*)?\d(?:[\d.]|-[ \t]*\n\s*(?=[\d.]))*(?:\s*/\s*\d{2,4})?"
_NOME_DE_LEI = (
    r"(?:"
    rf"(?:Decreto\s*-\s*)?L[eé][il1](?:\s+Complementar)?\s+{_NUM_LEI}"
    rf"|Decreto(?:\s*-\s*L[eé][il1])?\s+{_NUM_LEI}"
    rf"|Medida\s+Provis[óo]r[il1]a\s+{_NUM_LEI}"
    r"|Emenda\s+Constitucional\s+(?:n[º°o]?\.?\s*)?\d+(?:\s*/\s*\d{2,4})?"
    rf"|{_ocr_flex('Constituição')}(?:\s+(?:{_ocr_flex('Federal')}|{_ocr_flex('da República')}))?"
    rf"|{_ocr_flex('Consolidação das Leis do Trabalho')}"
    rf"|C[óo]d[il1]go(?:\s+(?:d[aeoc]s?\s+)?(?-i:{_PALAVRA_MAIUSC})){{1,4}}"
    rf"|Estatuto(?:\s+(?:d[aeoc]s?\s+)?(?-i:{_PALAVRA_MAIUSC})){{1,4}}"
    r"|Regimento\s+Interno\s+d[oa]\s+[A-Z]{2,4}"
    rf"|{_ocr_flex('Carta Magna')}"
    rf"|(?-i:LC)\s*{_NUM_LEI}"
    # `CPC/2015`, `CC/2002`, `CF/88`: o ano do diploma faz parte do nome.
    r"|(?-i:CF|CPC|CPP|CPM|CDC|CLT|CC|CE|CTN|ECA|LEP|CP|CTB|LINDB|RISTF|RISTJ)(?:/\d{2,4})?\b"
    r")"
)

#: Artigo de lei, com o nome da lei quando vier logo depois.
RX_ARTIGO = re.compile(
    # Milhar com ou sem ponto: `art. 1.134` e `artigo 1323` (este era cortado
    # em `artigo 132`, sem a lei — perdida E falso positivo).
    # Letra de OCR só ENTRE dígitos (`artigo 8b4`): na ponta, `5o` é ordinal.
    r"\bart(?:igo)?s?\.?\s*(?:\d{1,3}(?:\.\d{3})+|\d(?:\d|(?-i:[OIlSBbgZ])(?=\d)){0,3})(?:\s*[º°o])?"
    # `caput` com ou sem vírgula depois (`art. 93, caput da Constituição`).
    r"(?:\s*,?\s*caput\b)?"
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
    # O nome da lei é um SINTAGMA DE NOME DE LEI, não "qualquer coisa até a
    # vírgula": com prosa sem pontuação logo depois (`art. 93 da CF estabelece
    # parâmetros…`) a versão livre engolia a oração e perdia a citação por IoU.
    rf"(?:\s*,?\s*d[aeoc]s?\s+{_NOME_DE_LEI})?",
    re.IGNORECASE)

#: As formas genéricas — sem número, portanto nunca `real`.
#: O nome do relator, e **só** ele. A primeira versão terminava a citação
#: genérica com `[^.;]{0,60}`, que engolia a oração seguinte:
#: `Rcl de 2021, Rel.\nMin. Rosa Weber, no ponto em que afastou…` — span longo
#: demais, IoU abaixo de 0,5, e a citação contava como perdida **e** como
#: falso positivo. Nome próprio casa com maiúscula inicial ou caixa alta
#: inteira, porque o corpus tem as duas (`Rosa Weber`, `CARLOS AUGUSTO`).
#: `(?-i:…)`: o padrão que usa o nome roda com IGNORECASE, e sem o escopo a
#: "maiúscula inicial" casava qualquer palavra — `Flávio\nDino e Súmula nº`
#: engolia a súmula seguinte quando a prosa não punha vírgula depois do nome.
#: Até 7 palavras (`Luiz Philippe Vieira De Mello Filho`); o separador cruza uma
#: quebra de linha, nunca uma linha em BRANCO (`Rodrigues.\n\nIII. CONCLUSÃO`).
_SEP_NOME = r"(?:[ \t]+(?:\n[ \t]*)?|\n[ \t]*)"
_NOME_PROPRIO = (
    r"(?-i:(?:[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’.]*"
    rf"(?:{_SEP_NOME}(?:d[aeo]s?{_SEP_NOME})?[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’.]*){{0,6}}))"
)

#: POLÍTICA DA REFERÊNCIA GENÉRICA (release oficial v2, 23/09/2026).
#: Uma citação sem número só é `incompleta` quando traz uma ÂNCORA que aponta
#: para um julgado específico: a relatoria (com ou sem ano) ou "classe de ANO,
#: Rel.". No gabarito v2 todas as 15 incompletas genéricas do ajuste têm
#: tribunal + ano + relator, e os organizadores REMOVERAM as menções sem âncora
#: que o v1 anotava ("reiterados precedentes do Superior Tribunal de Justiça",
#: "artigo correspondente do Código de Processo Civil"). Menção a precedentes em
#: bloco, sem apontar um julgado, não é citação — nem pela sigla, nem por extenso.
#: As duas alternativas que casavam essas menções foram copiadas do gabarito v1
#: e viraram fonte de falso positivo; saíram.
#: Âncoras tolerantes ao OCR do nível 2 (`rclatoria`, `precedcnte`, `Mln.`,
#: `dc`), que o gabarito oficial mostra dentro das incompletas.
_ANCORA_JULGADO = "|".join(_ocr_flex(p) for p in
                           ("julgado", "julgamento", "precedente", "acórdão", "decisão",
                            "entendimento", "orientação"))
#: Quem relatou: `relatoria de`, `Rel. Min.`, `relator`, e as formas forenses
#: `da lavra de` e `relatado(a) por`.
_REL = (rf"(?:{_flexivel('relatoria')}|R{_flexivel('el')}\.?\s*M{_flexivel('in')}\.?"
        rf"|{_flexivel('relator')}|{_flexivel('lavra')}|{_flexivel('relatad')}[oa]\s+por)"
        # `relator o Ministro X`, `relatora a Min. Y`
        rf"\s*(?:d[ec]\s+|[oa]\s+(?:{_ocr_flex('Ministr')}[oa]|Min\.)\s+)?")
_ANO_OCR = rf"\d[\d{_OCR_DIG}]{{3}}"
RX_GENERICA = re.compile(
    r"(?:"
    # O ano pode vir antes do tribunal (`precedente de 2021 do TSE, da
    # relatoria de…`): até 40 caracteres entre a âncora e o tribunal.
    # Entre a âncora e o tribunal não cabe OUTRA âncora: vence a mais próxima
    # (`entendimento fixado em entendimento do STM…` começa no segundo).
    rf"(?:{_ANCORA_JULGADO})\s+(?:(?!{_ANCORA_JULGADO})[^.;]){{0,40}}?"
    rf"(?:d[oa]\s+)?{_TRIBUNAL}[^.;]{{0,90}}?"
    + _REL + _NOME_PROPRIO +
    # Tribunal antes da âncora: `STJ, em precedente de 2025 da lavra de X`.
    rf"|{_TRIBUNAL}\s*,\s*(?:em|no|num|numa)\s+(?:{_ANCORA_JULGADO})\s+[^.;]{{0,60}}?"
    + _REL + _NOME_PROPRIO +
    r"|"
    r"(?:" + _ALT_CLASSES + r")"
    r"(?:(?:\s*(?:no|na|nos|nas|em|do|da)\s+|\s*-\s*)(?:" + _ALT_CLASSES + r"))*"
    rf"\s+(?:d[oa]\s+{_TRIBUNAL}\s*,?\s*)?"
    # `REsp de 2021, Rel.` ou `AgRg-AP do STF (2024), Rel.`
    rf"(?:d[ec]\s+{_ANO_OCR}|\(\s*{_ANO_OCR}\s*\))\s*,\s*" + _REL + _NOME_PROPRIO +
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


#: Letra de OCR encostada em dígito -> dígito (`202S`, `201O`, `201G`, `l.74l`).
_OCR_DIGITO = {"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "G": "6", "Z": "2", "B": "8", "g": "9"}


def _conta_como_processo(d: str, bruto: str = "") -> bool:
    if len(d) < 3 or (len(d) == 4 and 1900 <= int(d) <= 2039):
        return False
    return not re.fullmatch(r"\d{5}-\d{3}", bruto)          # CEP (`AC 69900-000`)


def tem_numero_de_processo(trecho: str) -> bool:
    """O trecho traz um número que identifica autos (3+ dígitos que não sejam
    só um ANO, nem CEP)? `Rcl de 2021, Rel. Min. X` não traz; `REsp 1741784/PR` traz.

    O ANO sob OCR também não conta: `RR 202S`, `StM, 201G`, `2­023`, `2\\n 021`
    (letra de OCR colada, hífen invisível, quebra no meio). Por construção a
    leitura é MAIS restritiva que a crua: só diz sim quando a crua também diria."""
    t = trecho or ""
    crus = [(re.sub(r"\D", "", m.group()), m.group()) for m in re.finditer(r"\d+(?:[.\-/]\d+)*", t)]
    if not any(_conta_como_processo(d, b) for d, b in crus):
        return False
    limpo = re.sub(r"(?<=\d)[\s\u00ad\u200b\u200c\u200d\ufeff]+(?=\d)", "", t)
    limpo = re.sub(r"(?<=\d)[OoIlSGZBg]|[OoIlSGZBg](?=\d)", lambda m: _OCR_DIGITO[m.group()], limpo)
    return any(_conta_como_processo(d, b)
               for d, b in ((re.sub(r"\D", "", m.group()), m.group())
                            for m in re.finditer(r"\d+(?:[.\-/]\d+)*", limpo)))


_RX_TEMA_INICIO = re.compile(r"^\s*tem[aã]\b", re.IGNORECASE)


def numerada_que_vence_generica(trecho: str) -> bool:
    """Identificada que tira a genérica que a contém: tem número de processo e
    não é Tema (Tema fica como na versão anterior: o padrão dele ainda corta
    `Tema 1046` em `Tema 104`, e a genérica é o comportamento conhecido)."""
    return tem_numero_de_processo(trecho) and not _RX_TEMA_INICIO.match(trecho or "")


def _contem_estrito(g_ini: int, g_fim: int, n_ini: int, n_fim: int) -> bool:
    return g_ini <= n_ini and n_fim <= g_fim and (g_ini, g_fim) != (n_ini, n_fim)


def sem_generica_sobre_numerada(spans: list[Span]) -> list[Span]:
    """Uma GENÉRICA não pode engolir uma citação NUMERADA.

    `precedente do STJ (REsp 1741784/PR, Rel. Min. X)`: a âncora genérica vai
    até o relator e contém o REsp inteiro. Pelo critério do mais longo, a
    genérica vencia e a citação `real` sumia, virando uma `incompleta`. Uma
    referência com número de processo É identificada (o gabarito anota as
    genéricas só quando não há número), então a genérica que a contém sai."""
    numeradas = [s for s in spans if s.familia == "identificada" and numerada_que_vence_generica(s.trecho)]
    if not numeradas:
        return spans
    return [s for s in spans
            if not (s.familia == "generica"
                    and any(_contem_estrito(s.inicio, s.fim, n.inicio, n.fim) for n in numeradas))]


def _mesclar(spans: list[Span]) -> list[Span]:
    """Resolve sobreposição preferindo o span MAIS LONGO.

    A métrica casa por IoU >= 0,5 e recusa predições que se sobreponham entre
    si, então entregar duas versões do mesmo identificador é erro garantido. O
    mais longo vence porque costuma ser o que inclui classe e UF — e é o que o
    gabarito anota.
    """
    spans = sem_generica_sobre_numerada(spans)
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
    """Todos os spans de citação do documento, sem sobreposição.

    Duas passadas: no texto como está e numa cópia sem ruído de LAYOUT
    (`layout.sem_layout`: invisíveis, hifenização, letras espaçadas), com os
    spans da cópia devolvidos ao original pelo mapa de offsets. Em texto sem
    esse ruído a cópia é o próprio texto e a segunda passada não roda."""
    try:
        from layout import sem_layout
    except ImportError:
        from .layout import sem_layout

    achados = _extrair_em(texto, texto, list(range(len(texto))))
    copia, mapa = sem_layout(texto)
    if copia != texto:
        achados += _extrair_em(copia, texto, mapa)
    copia2, mapa2 = _sem_intrusos(copia, mapa)
    if copia2 != copia:
        achados += _extrair_em(copia2, texto, mapa2)
    return _mesclar(achados)


def _palavra_de_classe() -> str:
    """Qualquer palavra do vocabulário de classe (`classes.VOCAB`), com acento."""
    try:
        from classes import VOCAB
    except ImportError:
        from .classes import VOCAB
    acento = {"a": "[aáàâã]", "e": "[eéê]", "i": "[ií]", "o": "[oóôõ]", "u": "[uú]", "c": "[cç]"}
    return r"\b(?:" + "|".join("".join(acento.get(ch, ch) for ch in w)
                               for w in sorted(VOCAB, key=len, reverse=True)) + r")\b"


_PALAVRA_CLASSE = _palavra_de_classe()

#: LINHA INTRUSA (ordem de leitura de PDF em duas colunas): uma linha curta de
#: prosa, sem dígito e começando em minúscula, cai ENTRE a classe (ou o `nº`) e o
#: número — `Agravo Regimental na\nconforme se extrai dos autos\nReclamação nº…` —
#: ou NO MEIO da classe (`Mandado de\no que se verifica\nSegurança`,
#: `HABEAS\nnesse sentido\nCORPUS`). Só nesse encaixe exato ela é tirada (numa
#: terceira passada); em qualquer outro lugar a quebra de linha é prosa normal.
_RX_INTRUSA = re.compile(
    rf"(?:{_ALT_CLASSES}|{_ABREV_RUIDO}|\bn[º°o]\.?|{_PALAVRA_CLASSE})"
    rf"(?:\s+(?:{_CONECTIVO}|de|em|e))?[ \t]*"
    rf"(\n[ \t]*(?-i:[a-zà-ÿ])[^\n\d]{{3,60}}?[ \t]*)"
    rf"(?=\n[ \t]*(?:(?:n|ri|rn)?[º°o]\.?\s*\d|\d|TST-|(?:{_CONECTIVO}\s+)?(?:{_ALT_CLASSES})"
    rf"|{_PALAVRA_CLASSE}))",
    re.IGNORECASE)


def _sem_intrusos(texto: str, mapa: list[int]) -> tuple[str, list[int]]:
    cortes = [m.span(1) for m in _RX_INTRUSA.finditer(texto)]
    if not cortes:
        return texto, mapa
    fora = set()
    for a, b in cortes:
        fora.update(range(a, b))
    return ("".join(c for i, c in enumerate(texto) if i not in fora),
            [x for i, x in enumerate(mapa) if i not in fora])


def _extrair_em(texto: str, original: str, mapa: list[int]) -> list[Span]:
    """Os padrões sobre `texto`; spans em coordenadas de `original` via `mapa`."""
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
        i, f = mapa[i], mapa[f - 1] + 1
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
        # As letras de OCR aceitas dentro do número (`s`, `o`, `b`, `l`…) também
        # formam palavras: `recurso de revista sob o` casava como número. Um
        # identificador tem de ter dígitos de verdade — no mínimo três.
        if sum(c.isdigit() for c in m.group(1)) < 3:
            continue
        # Sigla GRUDADA num número anterior (`Protocolo nº 2025.MS.001177`,
        # `SEI 2024-RR-0042`) é pedaço de identificador administrativo, não o
        # começo de uma citação.
        antes = texto[max(0, m.start() - 2):m.start()]
        if antes[-1:].isdigit() or (antes[-1:] in (".", "-", "/") and antes[:1].isdigit()):
            continue
        # `Inquérito nº 3.301/2023`: número com ANO depois da barra é o inquérito
        # policial/administrativo (numeração por ano), não o `Inq 4.781/DF` do STF.
        if (re.match(r"inq", _sem_acento(m.group(0)), re.I)
                and re.search(r"/\s*(?:19|20)\d{2}\s*$", m.group(1))):
            continue
        if not _e_distrator(texto, m.start()):
            juntar(m, "identificada")
    for m in RX_CNJ.finditer(texto):
        # CNJ no cabeçalho é o número dos autos do próprio documento.
        if mapa[m.start()] < ZONA_CABECALHO or _e_distrator(texto, m.start()):
            continue
        juntar(m, "identificada")

    return achados
