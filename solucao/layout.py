"""Ruído de LAYOUT: o que muda a forma do texto sem mudar o que está escrito.

Invisíveis (soft hyphen, zero-width), NBSP, hifenização de fim de linha e letras
espaçadas (`R E s p   1 . 2 3 4`). Um leitor humano ignora tudo isso antes de ler
o número; a regex, não — e o OCR extremo produz exatamente isso.

* `normalizar(trecho)`: forma canônica de um TRECHO, para resolver/classificar.
  Não mexe em offsets (o span continua o do texto original).
* `sem_layout(texto)`: cópia do DOCUMENTO sem o ruído de layout + mapa de cada
  caractere da cópia para o original. As regras rodam também na cópia e os spans
  voltam ao original pelo mapa — é o que deixa as regras lerem o que o encoder
  lê quando o encoder falha.
"""
from __future__ import annotations

import html
import re
import unicodedata

INVISIVEIS = "­​‌‍﻿"
_TIRA_INVIS = dict.fromkeys(map(ord, INVISIVEIS), None)
_RX_HIFEN = re.compile(r"-[ \t]*\n[ \t]*")

#: GLIFOS: caracteres que um leitor humano lê como ASCII — homóglifos cirílicos/
#: gregos (artefato de extração de PDF e de OCR multilíngue), formas fullwidth,
#: ligaduras tipográficas, variedades de travessão e espaços Unicode.
#: `º`/`ª` ficam: são ordinais, não letras.
_HOMOGLIFOS = dict(zip("аеорсхуіјѕԁһӏАВЕНКМОРСТХЅІЈΑΒΕΗΙΚΜΝΟΡΤΧΥΖο",
                       "aeopcxyijsdhlABEHKMOPCTXSIJABEHIKMNOPTXYZo"))
_TRAVESSOES = "‐‑‒–—―−"
_ESPACOS = "              　"


def _glifo(c: str) -> str | None:
    """Troca de um caractere (None = fica como está)."""
    o = ord(c)
    if c in _HOMOGLIFOS:
        return _HOMOGLIFOS[c]
    if c in _ESPACOS:
        return " "
    if c in "ᵒ˚":                                              # ordinal sobrescrito
        return "º"
    if c in "⁄∕":                            # barra de fração/divisão do PDF (`854⁄MG`)
        return "/"
    if 0xFF01 <= o <= 0xFF5E:                                  # fullwidth ASCII
        return chr(o - 0xFEE0)
    if 0xFB00 <= o <= 0xFB06:                                  # ligaduras
        return unicodedata.normalize("NFKC", c)
    return None


#: CONVERSÃO de documento: entidade HTML não decodificada (texto raspado de página:
#: `n&ordm; 1.234`, `&nbsp;`, `&#8211;`), ênfase Markdown dos conversores
#: PDF->MD (`**REsp** nº 1.234`) e quebra de página/linha que não é `\n`
#: (form feed do pdftotext, separadores Unicode).
_RX_ENTIDADE = re.compile(r"&(?:#\d{2,5}|#[xX][0-9a-fA-F]{2,4}|[a-zA-Z]{2,8});")
_RX_MD = re.compile(r"(?<![\w*_])(\*\*|__|\*|_)(?=[^\s*_])[^\n*_]{1,80}?(?<=[^\s*_])\1(?![\w*_])")
_QUEBRAS = "\f\v  \u0085"


def _pre(texto: str) -> tuple[str, list[int] | None]:
    """(texto sem artefato de conversão, mapa -> original); mapa None = intacto."""
    if "&" not in texto and "*" not in texto and "_" not in texto \
            and not any(c in texto for c in _QUEBRAS):
        return texto, None
    cortes: dict[int, tuple[int, str]] = {}
    for m in _RX_ENTIDADE.finditer(texto):
        rep = html.unescape(m.group())
        if rep != m.group() and len(rep) == 1:
            cortes[m.start()] = (m.end(), rep)
    for m in _RX_MD.finditer(texto):
        k = len(m.group(1))
        cortes.setdefault(m.start(), (m.start() + k, ""))
        cortes.setdefault(m.end() - k, (m.end(), ""))
    if not cortes and not any(c in texto for c in _QUEBRAS):
        return texto, None
    chars, mapa, i = [], [], 0
    while i < len(texto):
        if i in cortes:
            fim, rep = cortes[i]
            chars.append(rep)
            mapa.extend([i] * len(rep))
            i = fim
            continue
        chars.append("\n" if texto[i] in _QUEBRAS else texto[i])
        mapa.append(i)
        i += 1
    return "".join(chars), mapa


def _digito(c: str) -> bool:
    return c.isdigit() or 0xFF10 <= ord(c) <= 0xFF19


def _troca(s: str, i: int) -> str | None:
    """Troca do caractere `s[i]`. Travessão só vira hífen COLADO dos dois lados
    (`7000807−10`, `410—SP`, `TST–Ag–RR`): solto na frase (`…0061 — proferido`) ele é pontuação, e
    virar `-` fazia `pr` de `proferido` ser lido como UF."""
    c = s[i]
    if c in _TRAVESSOES:
        # colado dos dois lados (`TST–Ag–RR`, `AgR–segundo`) é hífen de cadeia
        if 0 < i < len(s) - 1 and not s[i - 1].isspace() and not s[i + 1].isspace():
            return "-"
        return None
    return _glifo(c)


def glifos(s: str) -> str:
    """`s` com os glifos trocados (pode mudar o comprimento: ligaduras)."""
    if all(ord(c) <= 127 for c in s):
        return s
    return "".join(_troca(s, i) or c for i, c in enumerate(s))


def normalizar(trecho: str) -> str:
    """Forma canônica do trecho para RESOLVER (não muda offsets do span).

    Remove invisíveis, troca NBSP por espaço, junta letras espaçadas (`R E s p` ->
    `REsp`), desfaz hifenização de fim de linha e colapsa espaços."""
    s = glifos(_pre(trecho)[0].translate(_TIRA_INVIS))
    s = _RX_MOBILIA.sub("", s)
    s = re.sub(r"-\s*\n\s*", "", s)
    s = re.sub(r"\s*\n\s*", " ", s)
    # tokens de UM caractere separados por UM espaço -> juntar (`R E s p`, `1 . 2 3`);
    # 2+ espaços continuam sendo fronteira de palavra.
    anterior = None
    while anterior != s:
        anterior = s
        s = re.sub(r"(?:(?<=^)|(?<=\s))(\S) (?=\S(?:\s|$))", r"\1", s)
    # Dígitos separados por UM espaço são um número só (`art 1 37` = 137): ler
    # `art 1` carimbava o art. 1º (existe) numa citação do art. 137 (inventada).
    # Mas não quando o dígito da esquerda está COLADO a uma letra E à direita vem um
    # número de processo inteiro (5+ dígitos ou milhar): ali o dígito é letra da
    # classe lida pelo OCR (`RM5 68676`, `Especia1 1.718.894`). `art1 37` (texto
    # espaçado) continua juntando.
    s = re.sub(r"(?<=\d) (?=\d)(?!(?<=[A-Za-zÀ-ÿ]\d )(?:\d{1,3}(?:\.\d{3})+|\d{5,}))", "", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = s.replace("·", ".")
    # chamada de nota de rodapé colada no FIM (`3.334/MG(2)`, `3078/SP[5]`): o `2`
    # grudava no número do processo
    s = re.sub(r"(?<=[A-Za-z\d])\s?(?:\(\d{1,2}\)|\[\d{1,3}\])$", "", s.strip())
    return s.strip()


#: Sequência de letras espaçadas no DOCUMENTO: 5+ tokens de um caractere, cada um
#: separado do próximo por exatamente um espaço/quebra. Em prosa normal não
#: acontece (`e a o` tem 3); no `espaçar` do OCR extremo é a regra.
#: Entre palavras espaçadas cabem 2–4 espaços ou UMA quebra — nunca linha em branco.
_RX_ESPACADO = re.compile(
    r"(?<!\S)\S(?:[ \n]\S(?!\S)){4,}(?:(?:[ \t]{2,4}|[ \t]*\n[ \t]*)\S(?:[ \n]\S(?!\S))+)*")


#: MOBÍLIA DE PÁGINA caindo no meio de um parágrafo (erro de ordem de leitura da
#: extração de PDF): número de página, `fls.`, carimbo de assinatura, cabeçalho
#: do tribunal. Só a LINHA INTEIRA entre duas linhas com texto; na cópia ela some
#: e a citação partida (`Recurso\nDocumento assinado digitalmente\nOrdinário nº…`)
#: volta a ser uma só.
_RX_MOBILIA = re.compile(
    r"(?<=\S)[ \t]*\n[ \t]*(?:"
    r"(?i:p[áa]gina\s+\d{1,4}(?:\s+de\s+\d{1,4})?|fls?\.\s*\d{1,5}(?:\s*/\s*\d{1,5})?(?:\s*v(?:erso)?\.?)?"
    r"|documento\s+assinado\s+(?:digital|eletr[ôo]nica)mente\b[^\n]{0,120}"
    r"|este\s+documento\s+pode\s+ser\s+verificado\b[^\n]{0,160}"
    r"|poder\s+judici[áa]rio)"
    r"|-\s*\d{1,4}\s*-|\d{1,4}\s*/\s*\d{1,4}"
    r"|SUPREMO TRIBUNAL FEDERAL|SUPERIOR TRIBUNAL DE JUSTIÇA|SUPERIOR TRIBUNAL MILITAR"
    r"|TRIBUNAL SUPERIOR (?:DO TRABALHO|ELEITORAL))[ \t]*(?=\n[ \t]*\S)")


def sem_layout(texto: str) -> tuple[str, list[int]]:
    """(cópia sem ruído de layout, mapa cópia->original). Sem ruído, devolve o
    próprio texto (e o mapa identidade)."""
    base, m1 = _pre(texto)
    copia, m2 = _sem_layout(base)
    return (copia, m2) if m1 is None else (copia, [m1[j] for j in m2])


def _sem_layout(texto: str) -> tuple[str, list[int]]:
    manter = [True] * len(texto)
    trocar: dict[int, str] = {}
    for i, c in enumerate(texto):
        if c in INVISIVEIS:
            manter[i] = False
        elif ord(c) > 127 and (g := _troca(texto, i)) is not None:
            trocar[i] = g
    for m in _RX_MOBILIA.finditer(texto):
        for j in range(m.start(), m.end()):
            manter[j] = False
    for m in _RX_HIFEN.finditer(texto):
        a, b = m.start(), m.end()
        antes = next((texto[j] for j in range(a - 1, -1, -1) if manter[j]), "")
        depois = texto[b] if b < len(texto) else ""
        if antes.isalnum() and depois.isalnum():
            for j in range(a, b):
                manter[j] = False
    for m in _RX_ESPACADO.finditer(texto):
        # dentro da sequência: espaço simples some; 2+ espaços viram um (fronteira)
        j = m.start()
        while j < m.end():
            if texto[j] in " \n":
                k = j
                while k < m.end() and texto[k] in " \n":
                    k += 1
                for x in range(j + (1 if k - j >= 2 else 0), k):
                    manter[x] = False
                if k - j >= 2:
                    trocar[j] = " "
                j = k
            else:
                j += 1
    if all(manter) and not trocar:
        return texto, list(range(len(texto)))
    chars, mapa = [], []
    for i, c in enumerate(texto):
        if manter[i]:
            t = trocar.get(i, c)
            chars.append(t)
            mapa.extend([i] * len(t))
    return "".join(chars), mapa
