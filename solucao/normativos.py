"""Resolução de LEI e SÚMULA — os 18 registros que não são acórdão.

POR QUE ISTO É UM MÓDULO SEPARADO
---------------------------------
Buscar "Súmula 83 do STJ" no texto dos acórdãos devolve dezenas de documentos
que a **mencionam** — nenhum deles é a súmula. Os 18 registros de natureza
``sumula`` e ``dispositivo`` existem justamente para ser o alvo da resolução, e
resolvem por regra própria, não pelo índice de cabeçalho.

O PROBLEMA: O TEXTO NÃO DIZ QUEM ELE É
--------------------------------------
Os registros trazem só o conteúdo normativo:

* ``dispositivo`` começa em ``Art. NNN.`` — e **não diz de qual lei**. Art. 5º
  pode ser de qualquer código; aqui é da Constituição, mas isso só se sabe lendo.
* ``sumula`` traz o enunciado — e **não traz o número**. "Não se conhece do
  recurso especial pela divergência…" é a Súmula 83 do STJ, e o texto não diz.

A citação, ao contrário, dá exatamente o que falta: ``art. 373, I, do CPC``,
``Súmula Vinculante 10``. Ou seja, os dois lados são complementares, e ligá-los
é um trabalho de leitura — feito **uma vez, offline**, como o índice de
cabeçalho.

ISSO NÃO É AJUSTE À AMOSTRA
---------------------------
A base é **congelada**: o enunciado diz que o conjunto cego usa a mesma
cobertura de 1.016 registros. Portanto mapear os 18 uma vez vale igualmente para
a avaliação final — é indexação da base, não memorização do gabarito. As tabelas
abaixo foram derivadas lendo os 18 registros, e o mapeamento de cinco delas é
conferível no ``goldenset.csv``.
"""

from __future__ import annotations

import re
import unicodedata

#: Súmulas da base, identificadas pelo enunciado. `(tribunal, numero, vinculante)`.
#: Derivado da leitura dos 5 registros de natureza `sumula`.
SUMULAS: dict[int, tuple[str, int, bool]] = {
    1289710642: ("STJ", 83, False),
    1289710776: ("STJ", 211, False),
    1289711022: ("STJ", 443, False),
    1289712966: ("STF", 10, True),   # Súmula Vinculante 10
    1431369957: ("TST", 331, False),
}

#: Dispositivos da base: `(artigo_normalizado, sigla_da_lei)`. O artigo entra
#: como string de dígitos porque a citação varia entre `5º`, `5o` e `5`.
DISPOSITIVOS: dict[int, tuple[str, str]] = {
    10577194: ("276", "CE"),     # Código Eleitoral
    10590194: ("290", "CPM"),    # Código Penal Militar
    10606184: ("14", "CDC"),
    10626510: ("93", "CF"),
    10637358: ("896", "CLT"),
    10641213: ("7", "CF"),
    10641516: ("5", "CF"),
    10647746: ("818", "CLT"),
    10652044: ("312", "CPP"),
    10710324: ("477", "CLT"),
    10718759: ("186", "CC"),
    11304039: ("1", "LC64"),     # LC 64/1990
    28893055: ("373", "CPC"),
}

#: As duas tabelas acima são a leitura do db de DESENVOLVIMENTO. A avaliação
#: final roda sobre OUTRO .db (e-mail da organização, 29/09/2026), então
#: `carregar_da_base` as refaz a partir dos registros `sumula`/`dispositivo` do
#: db recebido, pelo cabeçalho de cada um ("Súmula n. 83 do STJ", "Artigo 276 da
#: Lei nº 4.737, de 15 de julho de 1965"). As leituras fixas ficam só como
#: reserva para um id conhecido cujo cabeçalho não seja legível.
_SUMULAS_DEV = dict(SUMULAS)
_DISPOSITIVOS_DEV = dict(DISPOSITIVOS)

#: Como cada lei é escrita nas citações. Ordem importa: o casamento é pelo
#: padrão mais longo primeiro, senão "CP" casaria dentro de "CPC".
def _ocr(literal: str) -> str:
    """Palavra minúscula sem acento -> padrão tolerante às trocas de OCR do
    nível 2 que o gabarito oficial mostra (`Fedcral`, `Júnlor`, `Lel`)."""
    # Consoantes (m↔rn, n→ri, h→b) são as trocas do ruído de OCR: `Vincularite`, `Magria`.
    return "".join({"e": "[ec]", "i": "[il1]", "o": "[o0]", " ": r"\s*",
                    "m": "(?:m|rn)", "n": "(?:n|ri|rn)", "h": "[hb]"}.get(c, c)
                   for c in literal)


def _lei_numero(numero: str) -> str:
    """`Lei nº 13.105/2015`, `Decreto-Lei 5.452/43`: o número identifica o código."""
    n = numero.replace(".", r"[.,]?")
    return rf"\b(?:decreto\s*-\s*)?{_ocr('lei')}\s*(?:n\S{{0,2}}\s*)?{n}\b"


NOMES_DE_LEI: list[tuple[str, str]] = [
    (rf"{_ocr('codigo de processo civil')}|\bcpc\b|\bc\.?p\.?c\.?\b|{_lei_numero('13.105')}", "CPC"),
    (rf"{_ocr('codigo de processo penal')}(?! m[il1]l[il1]tar)|\bcpp\b|{_lei_numero('3.689')}", "CPP"),
    (rf"{_ocr('codigo penal militar')}|\bcpm\b|{_lei_numero('1.001')}", "CPM"),
    (rf"{_ocr('codigo de defesa do consumidor')}|\bcdc\b|{_lei_numero('8.078')}", "CDC"),
    (rf"{_ocr('consolidacao das leis do trabalho')}|\bclt\b|{_lei_numero('5.452')}", "CLT"),
    (rf"{_ocr('codigo eleitoral')}|\bce\b|{_lei_numero('4.737')}", "CE"),
    (rf"{_ocr('codigo civil')}|\bcc\b|{_lei_numero('10.406')}", "CC"),
    # `ef/88`: o OCR troca c->e; com o `/88` não há ambiguidade.
    (rf"{_ocr('constituicao')} (?:{_ocr('federal')}|fedcral|da {_ocr('republica')})|\bcf(?:/88)?\b|"
     r"\b[ce]f\s*/\s*88\b|"
     rf"\bcarta magna\b|{_ocr('constituicao')}", "CF"),
    (rf"{_ocr('lei complementar')} (?:n\S{{0,2}}\s*)?64\b|\blc\s*64\b", "LC64"),
]

#: O número do artigo pode vir com separador de milhar (``art. 1.134``). Capturar
#: só ``\d{1,4}`` pararia no ponto e leria "1.134" como artigo **1** — medido:
#: isso fazia ``art. 1.134 da Lei 13.105/2015`` (inventada) resolver para o
#: art. 1º da LC 64, ou seja, uma alucinação carimbada como verificada. É
#: exatamente o erro que a penalidade τ pune em dobro.
#: Dentro do número, `O`/`I`/`l` são OCR de dígito (`artigo 29O do CPM`). O
#: número é casado SEM ignorar caixa de propósito: `5o` é ordinal (5º), não 50.
_DIG_OCR_ARTIGO = r"[\dOIl]"
_RX_ARTIGO = re.compile(
    rf"(?i:\bart(?:igo)?s?\.?)\s*(\d{_DIG_OCR_ARTIGO}{{0,2}}(?:\.{_DIG_OCR_ARTIGO}{{3}})+"
    rf"|\d{_DIG_OCR_ARTIGO}{{0,3}})")


def _numero_artigo(bruto: str) -> str:
    n = bruto.replace(".", "").translate(str.maketrans({"O": "0", "I": "1", "l": "1"}))
    return n.lstrip("0") or "0"
#: O `S` inicial também é vítima do OCR — o goldenset traz `5úmula 211 do
#: STJ` —, e a forma abreviada `Súm. 166` aparece do mesmo jeito. Sem as duas,
#: a súmula não resolvia e uma citação `real` saía como `inventada`.
_RX_SUMULA = re.compile(
    rf"\b[s5][uú5](?:mula|m\.)\s*({_ocr('vinculante')}\s*)?(?:n?[º°o]?\.?\s*)?(\d(?-i:[\dOIlSgBZ]){{0,3}})",
    re.IGNORECASE)
#: `número 83 da Súmula do STJ`, `verbete nº 10 da Súmula Vinculante`.
_RX_SUMULA_ENUNCIADO = re.compile(
    r"\b(?:enunciado|verbete|n[úu]mero)\s+(?:n[º°o]?\.?\s*)?(\d{1,4})\s+da\s+s[úu]mula"
    r"(\s+vinculante)?", re.IGNORECASE)
#: `SV 10`, `S.V. nº 10`: abreviação de Súmula Vinculante.
_RX_SV = re.compile(r"\bS\.?\s?V\.?\s*(?:n[º°o]?\.?\s*)?(\d{1,3})\b")
_OCR_PARA_DIGITO = str.maketrans({"O": "0", "I": "1", "l": "1", "S": "5", "g": "9",
                                  "B": "8", "Z": "2"})
_RX_TRIBUNAL = re.compile(r"\b(STF|STJ|TST|TSE|STM)\b", re.IGNORECASE)
#: Nome por extenso -> sigla, sobre o texto em `_plano` (tolerante ao OCR).
_TRIBUNAL_EXTENSO = [
    (re.compile(_ocr(p)), s) for p, s in (
        ("supremo tribunal federal", "STF"), ("superior tribunal de justica", "STJ"),
        ("tribunal superior do trabalho", "TST"), ("tribunal superior eleitoral", "TSE"),
        ("superior tribunal militar", "STM"))
]


def tribunal_citado(trecho: str) -> str | None:
    """Sigla do tribunal mencionado no trecho, pela sigla ou pelo nome por extenso."""
    m = _RX_TRIBUNAL.search(trecho or "")
    if m:
        return m.group(1).upper()
    p = _plano(trecho)
    for rx, sigla in _TRIBUNAL_EXTENSO:
        if rx.search(p):
            return sigla
    return None


def _plano(texto: str) -> str:
    """Minúsculas sem acento e com espaços colapsados — a forma em que os
    padrões acima são escritos. O nível 2 quebra linha no meio do nome da lei
    (``Código\\nde Processo Penal``); sem colapsar, a lei não é reconhecida e,
    como o artigo exige lei identificada, um `real` sairia `inventada`."""
    sem = "".join(c for c in unicodedata.normalize("NFD", texto or "")
                  if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", sem).lower()


def lei_citada(trecho: str) -> str | None:
    """Sigla da lei mencionada no trecho, ou ``None``."""
    p = _plano(trecho)
    for padrao, sigla in NOMES_DE_LEI:
        if re.search(padrao, p):
            return sigla
    return _lei_generica(p)


# ------------------------------------------------------------------ base recebida
#
# Leis que não estão em NOMES_DE_LEI ganham uma sigla GENÉRICA pelo número
# (`LEI9504`, `LC35`, `DEC1234`). Só são reconhecidas numa citação quando a base
# recebida tem um dispositivo dessa lei: sem isso, a leitura é exatamente a de
# antes (a lei fica "nomeada mas fora da base"), e nada muda no db de
# desenvolvimento, que só tem as leis de NOMES_DE_LEI.

_SIGLAS_FIXAS = frozenset(s for _, s in NOMES_DE_LEI)
#: Número da lei (só dígitos) -> sigla fixa. `1002` é o CPPM, que a leitura
#: robusta já conhece por nome.
_SIGLA_POR_NUMERO = {"13105": "CPC", "3689": "CPP", "1001": "CPM", "1002": "CPPM",
                     "8078": "CDC", "5452": "CLT", "4737": "CE", "10406": "CC"}
#: Nome popular -> sigla genérica (sobre `_plano`). Só vale se a base tiver a lei.
_APELIDOS = [(re.compile(p), s) for p, s in (
    (r"codigo de processo penal militar|\bcppm\b", "CPPM"),
    (r"codigo penal(?! militar)|\bcp\b", "LEI2848"),
    (r"codigo tributario nacional|\bctn\b", "LEI5172"),
    (r"estatuto da crianca e do adolescente|\beca\b", "LEI8069"),
    (r"lei das eleicoes", "LEI9504"),
    (r"lei dos partidos politicos", "LEI9096"),
    (r"lei de execucao penal|\blep\b", "LEI7210"),
    (r"lei maria da penha", "LEI11340"),
    (r"lei de improbidade", "LEI8429"),
    (r"lei de drogas|lei antidrogas", "LEI11343"),
    (r"codigo de transito brasileiro|\bctb\b", "LEI9503"),
    (r"estatuto do idoso|estatuto da pessoa idosa", "LEI10741"),
    (r"lei dos juizados especiais", "LEI9099"),
    (r"lei do mandado de seguranca", "LEI12016"),
    (r"lei de introducao as normas do direito brasileiro|\blindb\b", "LEI4657"),
    (r"lei da acao civil publica", "LEI7347"),
    (r"estatuto da (?:advocacia|oab)", "LEI8906"),
    (r"lei organica da magistratura|\bloman\b", "LC35"),
    (r"lei de responsabilidade fiscal|\blrf\b", "LC101"),
)]
_NUM_LEI = r"(\d{1,3}(?:[.,]?\d{3})?)\b"
_RX_LEI_GENERICA = re.compile(
    rf"\b(?:(decreto\s*-\s*{_ocr('lei')})|({_ocr('lei')}\s*{_ocr('complementar')})|({_ocr('lei')})|({_ocr('decreto')}))"
    rf"\s*(?:n\S{{0,2}}\s*)?{_NUM_LEI}")


def _sigla_de_lei(tipo: str, numero: str) -> str:
    """`tipo` em {lei, lc, decreto}; `numero` com ou sem pontuação."""
    d = re.sub(r"\D", "", numero).lstrip("0")
    if tipo == "lc":
        return f"LC{d}"
    if tipo == "decreto":
        return f"DEC{d}"
    return _SIGLA_POR_NUMERO.get(d, f"LEI{d}")


def _siglas_extras() -> set[str]:
    return {s for _, s in DISPOSITIVOS.values()} - _SIGLAS_FIXAS


def _lei_generica(p: str) -> str | None:
    extras = _siglas_extras()
    if not extras:
        return None
    for rx, sigla in _APELIDOS:
        if sigla in extras and rx.search(p):
            return sigla
    for m in _RX_LEI_GENERICA.finditer(p):
        tipo = "lc" if m.group(2) else "decreto" if m.group(4) else "lei"
        sigla = _sigla_de_lei(tipo, m.group(5))
        if sigla in extras:
            return sigla
    return None


_RX_CAB_SUMULA = re.compile(
    r"s[úu]mula\s+(vinculante\s+)?(?:n[º°o]?\.?\s*)?(\d{1,4})\b(?:\s+d[oa]\s+([A-Za-z]{2,5})\b)?", re.IGNORECASE)
_RX_RODAPE_SUMULA = re.compile(r"\(\s*S[ÚU]MULA\s+(VINCULANTE\s+)?(\d{1,4})\s*,", re.IGNORECASE)
_RX_CAB_ARTIGO = re.compile(r"^\s*art(?:igo)?\.?\s*(\d{1,3}(?:\.?\d{3})*)", re.IGNORECASE)


def ler_sumula(texto: str, tribunal: str | None) -> tuple[str, int, bool] | None:
    """`(tribunal, numero, vinculante)` de um registro `sumula`, ou None."""
    linha = (texto or "").strip().split("\n", 1)[0]
    m = _RX_CAB_SUMULA.match(linha) or _RX_RODAPE_SUMULA.search(texto or "")
    if not m:
        return None
    trib = (tribunal or (m.group(3) if m.re is _RX_CAB_SUMULA else None) or "").upper()
    if trib not in ("STF", "STJ", "TST", "TSE", "STM"):
        return None
    return trib, int(m.group(2)), bool(m.group(1))


def ler_dispositivo(texto: str) -> tuple[str, str] | None:
    """`(artigo, sigla)` de um registro `dispositivo`, pela 1ª linha
    ("Artigo 7º da Constituição Federal de 1988"), ou None."""
    linha = _plano((texto or "").strip().split("\n", 1)[0])
    m = _RX_CAB_ARTIGO.match(linha)
    if not m:
        return None
    artigo = _numero_artigo(m.group(1))
    resto = linha[m.end():]
    if re.search(r"\bconstituicao\b", resto):
        return artigo, "CF"
    for rx, tipo in ((r"decreto\s*-\s*lei", "lei"), (r"lei\s+complementar", "lc"),
                     (r"\blei\b", "lei"), (r"\bdecreto\b", "decreto")):
        mm = re.search(rx + r"\s*(?:n\S{0,2}\s*)?(\d{1,3}(?:[.,]?\d{3})?)\b", resto)
        if mm:
            return artigo, _sigla_de_lei(tipo, mm.group(1))
    return None


def carregar_da_base(registros) -> dict:
    """Refaz SUMULAS e DISPOSITIVOS a partir dos registros não-acórdão da base
    recebida: iterável de `(id, natureza, tribunal, texto)`. Id sem cabeçalho
    legível usa a leitura fixa do db de desenvolvimento, se houver; senão fica
    de fora (e um aviso vai para o relatório). Devolve esse relatório."""
    sumulas: dict[int, tuple[str, int, bool]] = {}
    dispositivos: dict[int, tuple[str, str]] = {}
    ilegiveis: list[int] = []
    for id_, natureza, tribunal, texto in registros:
        id_ = int(id_)
        if natureza == "sumula":
            lido = ler_sumula(texto, tribunal) or _SUMULAS_DEV.get(id_)
            if lido:
                sumulas[id_] = lido
            else:
                ilegiveis.append(id_)
        elif natureza == "dispositivo":
            lido = ler_dispositivo(texto) or _DISPOSITIVOS_DEV.get(id_)
            if lido:
                dispositivos[id_] = lido
            else:
                ilegiveis.append(id_)
    SUMULAS.clear()
    SUMULAS.update(sumulas)
    DISPOSITIVOS.clear()
    DISPOSITIVOS.update(dispositivos)
    return {"sumulas": len(sumulas), "dispositivos": len(dispositivos), "ilegiveis": ilegiveis,
            "siglas_novas": sorted(_siglas_extras())}


#: O trecho NOMEIA uma lei (mesmo que não seja uma das nossas)? Usado só quando
#: `lei_citada` não reconheceu a lei: aí a lei nomeada está FORA da base.
_RX_LEI_NOMEADA = re.compile(
    rf"\b{_ocr('lei')}\b|\b{_ocr('decreto')}|\b{_ocr('medida provisoria')}|\b{_ocr('codigo')}\b"
    rf"|\b{_ocr('constituicao')}\b|\b{_ocr('estatuto')}\b|\b{_ocr('regimento')}\b"
    rf"|\b{_ocr('resolucao')}\b|\bportaria\b|\binstrucao normativa\b|\bemenda\b")


def resolver_dispositivo(trecho: str) -> list[int]:
    """Ids canônicos compatíveis com uma citação de artigo de lei CONHECIDA.

    Exige a lei identificada. A versão anterior casava o artigo com QUALQUER lei
    quando a lei não era reconhecida — e aí uma citação inventada como
    ``art. 5º da Lei 9.504/1997`` resolvia para o art. 5º da CF e saía `real`,
    que é exatamente o erro grave que τ pune.
    """
    m = _RX_ARTIGO.search(trecho or "")
    if not m:
        return []
    sigla = lei_citada(trecho)
    if sigla is None:
        return []
    artigo = _numero_artigo(m.group(1))
    return [i for i, (a, s) in DISPOSITIVOS.items() if a == artigo and s == sigla]


def artigo_sem_lei(trecho: str) -> bool:
    """Artigo citado sem nenhuma lei identificável no trecho (``art. 14``,
    ``art. 14 desta Lei``). A referência existe mas não aponta um dispositivo:
    é `incompleta`, nunca `real` e nunca `inventada`."""
    if not _RX_ARTIGO.search(trecho or "") or lei_citada(trecho):
        return False
    p = _plano(trecho)
    anafora = re.search(r"\b(?:desta|nesta|da referida|do referido|deste|neste)\b", p)
    return bool(anafora) or not _RX_LEI_NOMEADA.search(p)


def resolver_sumula(trecho: str) -> list[int]:
    """Ids canônicos compatíveis com uma citação de súmula.

    ``vinculante`` é discriminante: Súmula Vinculante 10 (STF) não é a Súmula 10
    de tribunal nenhum. Quando o trecho não nomeia o tribunal nem "vinculante",
    o número sozinho pode casar com mais de uma — e aí é `incompleta`.
    """
    m = _RX_SUMULA.search(trecho or "")
    if m:
        vinculante, numero = bool(m.group(1)), int(m.group(2).translate(_OCR_PARA_DIGITO))
    elif (m := _RX_SUMULA_ENUNCIADO.search(trecho or "")):
        vinculante, numero = bool(m.group(2)), int(m.group(1))
    elif (m := _RX_SV.search(trecho or "")):
        vinculante, numero = True, int(m.group(1))
    else:
        return []
    tribunal = tribunal_citado(trecho)
    saida = []
    for i, (tb, num, vinc) in SUMULAS.items():
        if num != numero:
            continue
        if vinculante and not vinc:
            continue
        if not vinculante and vinc and tribunal not in (None, "STF"):
            continue
        if tribunal and tb != tribunal:
            continue
        saida.append(i)
    return saida


# ------------------------------------------------------------------ leitura robusta (recurso)
#
# Para o OCR extremo que o braço neural encontra: letras espaçadas, invisíveis,
# texto colado, `Códlgo Perial Milltar`, `Súrnula riº 331`. A leitura acima
# depende de regex sobre texto quase limpo; esta compacta o trecho e casa as
# palavras-chave por DISTÂNCIA DE EDIÇÃO. Só é consultada quando a leitura
# normal não resolve — em texto normal nada muda.

_INVIS = dict.fromkeys(map(ord, "­​‌‍﻿"), None)
#: nome compacto (sem espaço, sem acento, minúsculo) -> sigla. Longos casam por
#: distância de edição; siglas só exatas, logo depois de `da/do/de`.
_LEI_LONGA = [
    ("codigodeprocessopenalmilitar", "CPPM"), ("codigodeprocessocivil", "CPC"),
    ("codigodeprocessopenal", "CPP"), ("codigopenalmilitar", "CPM"),
    ("codigodedefesadoconsumidor", "CDC"), ("consolidacaodasleisdotrabalho", "CLT"),
    ("codigoeleitoral", "CE"), ("codigocivil", "CC"), ("constituicaofederal", "CF"),
    ("constituicaodarepublica", "CF"), ("cartamagna", "CF"), ("leicomplementar64", "LC64"),
]
_LEI_SIGLA = re.compile(r"d[aeo]s?(cppm|cpc|cpp|cpm|cdc|clt|lc64|cf|cc|ce)(?![a-z])")
_LEI_NUMERO = {"13105": "CPC", "8078": "CDC", "10406": "CC", "4737": "CE", "5452": "CLT",
               "3689": "CPP", "1001": "CPM"}
_TRIB_LONGO = [("supremotribunalfederal", "STF"), ("superiortribunaldejustica", "STJ"),
               ("tribunalsuperiordotrabalho", "TST"), ("tribunalsuperioreleitoral", "TSE"),
               ("superiortribunalmilitar", "STM")]


def _dist_sub(p: str, t: str) -> int:
    """Menor distância de edição entre `p` e QUALQUER trecho de `t` (Sellers)."""
    if not p:
        return 0
    ant = [0] * (len(t) + 1)
    for i, cp in enumerate(p, 1):
        cur = [i] + [0] * len(t)
        for j, ct in enumerate(t, 1):
            cur[j] = min(ant[j] + 1, cur[j - 1] + 1, ant[j - 1] + (cp != ct))
        ant = cur
    return min(ant)


def _compacto(trecho: str, agressivo: bool = True) -> str:
    """Minúsculo, sem acento, sem espaço/invisível; pontuação vira `_` (fronteira
    entre grupos de dígitos: `276,§1º` não pode virar o artigo 2761).

    `agressivo=False` pula a passada de letra ISOLADA -> dígito: é a leitura
    certa para o número do ARTIGO, que tem 1–4 dígitos e vive cercado de
    palavras curtas que a passada agressiva transformaria em dígito (`go 818`
    -> 90818, `7, II I` -> 7111, `533 DO` -> 53300)."""
    from indice_cabecalho import _LETRA_POR_DIGITO, consertar_ocr_agressivo
    s = (trecho or "").translate(_INVIS).replace(" ", " ")
    s = re.sub(r"-\s*\n\s*", "", s)
    s = re.sub(r"[ \t]*\n[ \t]*", " ", s)
    # Letras espaçadas (`1 4 D a`) primeiro se juntam — senão toda letra parece
    # "isolada" e a passada agressiva faria de `D a` um zero.
    anterior = None
    while anterior != s:
        anterior = s
        s = re.sub(r"(?:(?<=^)|(?<=\s))(\S) (?=\S(?:\s|$))", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    # Letra -> dígito só ENTRE dígitos (`2O13`) ou ISOLADA (agressiva). A regra
    # "encostada num dígito" das citações de processo aqui erraria: em texto
    # colado, `art. 14Da Lei` viraria o artigo 140.
    s = re.sub(r"(?<=\d)[A-Za-z|](?=\d)", lambda m: _LETRA_POR_DIGITO.get(m.group(), m.group()), s)
    if agressivo:
        s = consertar_ocr_agressivo(s)                            # antes da caixa: B=8, b=6
    s = re.sub(r"\s+", "", _plano(s).replace("·", "."))
    s = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", s)              # milhar: 2.115 / 8,078
    s = re.sub(r"n[º°o]?\.?(?=\d)", "", s)                        # `nº`, `no` antes do número
    s = re.sub(r"[^a-z0-9/]+", "_", s)
    return s.strip("_")


def _dobrar(s: str) -> str:
    """Dobra as confusões de OCR para uma forma única (aplicada aos DOIS lados)."""
    for a, b in (("rn", "m"), ("ri", "n"), ("cl", "d"), ("vv", "w"), ("l", "i"), ("_", "")):
        s = s.replace(a, b)
    return s


def _casa(nome: str, c: str, folga: int | None = None) -> bool:
    n, t = _dobrar(nome), _dobrar(c)
    return _dist_sub(n, t) <= (max(2, len(n) // 6) if folga is None else folga)


def _lei_robusta(c: str) -> str | None:
    for nome, sigla in _LEI_LONGA:
        if _casa(nome, c):
            return sigla
    m = _LEI_SIGLA.search(c.replace("_", ""))
    if m:
        return m.group(1).upper()
    for num, sigla in _LEI_NUMERO.items():
        for mm in re.finditer(num, c):
            if _dist_sub(_dobrar("lei"), _dobrar(c[max(0, mm.start() - 6):mm.start()])) <= 1:
                return sigla
    # Lei fora da lista fixa, só se a base recebida tiver dispositivo dela.
    extras = _siglas_extras()
    if extras:
        for mm in re.finditer(r"le[il1](complementar)?_?(\d{2,6})", c):
            sigla = _sigla_de_lei("lc" if mm.group(1) else "lei", mm.group(2))
            if sigla in extras:
                return sigla
    return None


def resolver_robusto(trecho: str) -> tuple[list[int], str] | None:
    """(ids, rota) ou None. Súmula por palavra-chave aproximada; artigo + lei aproximada."""
    c = _compacto(trecho)
    if not c:
        return None
    eh_sumula = ((_casa("sumula", c, 1) and not c.startswith(("art", "arl"))) or re.match(r"sv_?\d", c)
                 or re.match(r"s[u5]m_?\d", c) or _casa("enunciado", c, 2) or _casa("verbete", c, 1))
    if eh_sumula:
        m = re.search(r"(\d{1,4})", c)
        if not m:
            return None
        numero = int(m.group(1))
        vinc = _casa("vinculante", c, 2) or c.startswith("sv")
        trib = next((t for t in ("stf", "stj", "tst", "tse", "stm") if t in c.replace("_", "")), None)
        trib = trib.upper() if trib else next((s for n, s in _TRIB_LONGO if _casa(n, c, 3)), None)
        ids = [i for i, (tb, num, v) in SUMULAS.items()
               if num == numero and (v == vinc or (not vinc and trib in (None, "STF") and v))
               and (trib is None or tb == trib)]
        return ids, "robusto:sumula"
    # Número do artigo: dígitos logo depois da palavra (só pontuação no meio) e
    # sem 5º dígito. Primeiro a leitura conservadora; a agressiva só se ela não
    # achar número nenhum (`art. l06` com o `l` encostado na palavra).
    rx_art = re.compile(r"(?:artigo|artlgo|art|arl|rt)_?(\d{1,4})(?!\d)")
    conservador = _compacto(trecho, agressivo=False)
    m_agr = rx_art.search(c)
    m = rx_art.search(conservador) or m_agr
    if not m:
        return None
    # A LEI pode precisar da passada agressiva (`8.07 B/19 g 0` -> 8078/1990),
    # mesmo quando o número do artigo não precisou.
    cauda = conservador[m.end():] if m is not m_agr else c[m.end():]
    sigla = _lei_robusta(cauda) or _lei_robusta(c[m_agr.end():] if m_agr else c)
    if sigla is None:
        # `Lei nº 13.467/2017` fora da lista: a lei ESTÁ identificada (pelo
        # número), só não existe na base -> sem id (inventada), não "sem lei".
        if re.match(r"_?d[aeo]s?_?le[il1](?:complementar)?_?\d{3,}", cauda):
            return [], "robusto:lei:desconhecida"
        return None
    artigo = m.group(1).lstrip("0") or "0"
    return [i for i, (a, s) in DISPOSITIVOS.items() if a == artigo and s == sigla], f"robusto:lei:{sigla}"


def resolver(trecho: str) -> tuple[list[int], str]:
    ids, rota = _resolver_normal(trecho)
    if rota in ("nenhuma", "dispositivo_sem_lei"):
        r = resolver_robusto(trecho)
        # `desconhecida` só corrige o "sem lei"; um `nenhuma` já dizia o mesmo.
        if r is not None and not (r[1] == "robusto:lei:desconhecida" and rota == "nenhuma"):
            return r
    return ids, rota


def _resolver_normal(trecho: str) -> tuple[list[int], str]:
    """Resolve um trecho normativo. Devolve `(ids, rota)`.

    A súmula é testada antes do artigo porque uma citação de súmula pode conter
    referência a artigo dentro do enunciado (``Súmula Vinculante 10`` remete ao
    art. 97 da CF), e o artigo casaria errado.
    """
    ids = resolver_sumula(trecho)
    if ids:
        return ids, "sumula"
    if artigo_sem_lei(trecho):
        return [], "dispositivo_sem_lei"
    ids = resolver_dispositivo(trecho)
    if ids:
        return ids, "dispositivo"
    return [], "nenhuma"


def parece_normativo(trecho: str) -> bool:
    """O trecho fala de lei/súmula? Decide qual resolvedor tentar primeiro."""
    p = _plano(trecho)
    return bool(_RX_SUMULA.search(p) or _RX_SUMULA_ENUNCIADO.search(p) or _RX_ARTIGO.search(p)
                or _RX_SV.search(trecho or "")
                or re.search(r"\blei\s+n|\bdecreto|\bmedida provis", p))
