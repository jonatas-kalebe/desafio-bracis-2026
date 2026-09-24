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

import re

INVISIVEIS = "­​‌‍﻿"
_TIRA_INVIS = dict.fromkeys(map(ord, INVISIVEIS), None)
_RX_HIFEN = re.compile(r"-[ \t]*\n[ \t]*")


def normalizar(trecho: str) -> str:
    """Forma canônica do trecho para RESOLVER (não muda offsets do span).

    Remove invisíveis, troca NBSP por espaço, junta letras espaçadas (`R E s p` ->
    `REsp`), desfaz hifenização de fim de linha e colapsa espaços."""
    s = trecho.translate(_TIRA_INVIS).replace(" ", " ")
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
    s = re.sub(r"(?<=\d) (?=\d)", "", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = s.replace("·", ".")
    return s.strip()


#: Sequência de letras espaçadas no DOCUMENTO: 5+ tokens de um caractere, cada um
#: separado do próximo por exatamente um espaço/quebra. Em prosa normal não
#: acontece (`e a o` tem 3); no `espaçar` do OCR extremo é a regra.
#: Entre palavras espaçadas cabem 2–4 espaços ou UMA quebra — nunca linha em branco.
_RX_ESPACADO = re.compile(
    r"(?<!\S)\S(?:[ \n]\S(?!\S)){4,}(?:(?:[ \t]{2,4}|[ \t]*\n[ \t]*)\S(?:[ \n]\S(?!\S))+)*")


def sem_layout(texto: str) -> tuple[str, list[int]]:
    """(cópia sem ruído de layout, mapa cópia->original). Sem ruído, devolve o
    próprio texto (e o mapa identidade)."""
    manter = [True] * len(texto)
    trocar: dict[int, str] = {}
    for i, c in enumerate(texto):
        if c in INVISIVEIS:
            manter[i] = False
        elif c == " ":
            trocar[i] = " "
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
            chars.append(trocar.get(i, c))
            mapa.append(i)
    return "".join(chars), mapa
