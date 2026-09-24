"""Ruído v3: famílias de degradação que o `ruido.py` não cobre (pesquisa de 24/09/2026).

Fontes das ideias (literatura de pós-OCR e de extração de PDF):
* corrupção por CONFUSÃO DE GLIFO com nível de erro (CER) controlado, com
  inserções/remoções/fusões — em vez de uma lista fixa de trocas;
* erros de ORDEM DE LEITURA: fragmento de outra coluna / cabeçalho / rodapé /
  número de página caindo no meio do texto;
* artefatos de extração de PDF: homóglifos Unicode (cirílico/grego idênticos ao
  latino), dígitos fullwidth, variedade de travessões e aspas, ligaduras.
E variações de ESCRITA do mundo real: `n.º`/`nr.`/`núm.`, número com espaço ou
vírgula de milhar.

Cada função recebe a citação e devolve (texto, op). O invariante de
resolubilidade do `ruido.py` vale onde a família o permite: dígito só vira
glifo que um leitor humano ainda reconhece como aquele dígito.
"""
from __future__ import annotations

import random

#: Letra latina -> homóglifo (cirílico/grego) visualmente idêntico.
HOMOGLIFOS = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і",
              "A": "А", "B": "В", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О", "P": "Р",
              "C": "С", "T": "Т", "X": "Х", "S": "Ѕ", "I": "І", "J": "Ј"}
FULLWIDTH = {str(d): chr(0xFF10 + d) for d in range(10)}
TRAVESSOES = ["-", "‐", "‑", "‒", "–", "—", "−"]
LIGADURAS = {"fi": "ﬁ", "fl": "ﬂ", "ff": "ﬀ"}
#: Confusões de glifo (letra->letras), mais ricas que o LETRA_OCR do ruido.py.
GLIFOS = {"m": ["rn", "nn", "in"], "n": ["ri", "u", "h"], "h": ["b", "li"], "u": ["ii", "v", "n"],
          "d": ["cl", "ol"], "w": ["vv"], "e": ["c", "o"], "c": ["e", "("], "o": ["a", "e"],
          "a": ["o", "e"], "l": ["I", "1", "|"], "i": ["l", "í", "1"], "r": ["t", "n"],
          "t": ["f", "l"], "s": ["5"], "g": ["q", "9"], "b": ["h", "6"], "ç": ["c", "q"],
          "ã": ["a", "à"], "é": ["e", "ê"], "õ": ["o"], "N": ["H", "Ñ"], "R": ["K", "B"],
          "E": ["F", "B"], "S": ["5", "$"]}
PAGINAS = ["Página {p} de {q}", "- {p} -", "fls. {p}", "Documento assinado digitalmente",
           "Este documento pode ser verificado no endereço eletrônico",
           "SUPERIOR TRIBUNAL DE JUSTIÇA", "Poder Judiciário", "{p}/{q}"]
COLUNA = ["a parte recorrente sustenta", "nos termos do voto", "conforme se extrai dos autos",
          "o que se verifica", "em sede de agravo", "nesse sentido"]
NROS = ["nº", "n.º", "Nº", "N.º", "nr.", "núm.", "número", "n.", "No.", "Nro."]


def homoglifos(rng: random.Random, s: str, taxa: float = 0.35) -> tuple[str, str]:
    return "".join(HOMOGLIFOS.get(c, c) if rng.random() < taxa else c for c in s), "v3_homoglifos"


def fullwidth(rng: random.Random, s: str, taxa: float = 0.5) -> tuple[str, str]:
    return "".join(FULLWIDTH.get(c, c) if rng.random() < taxa else c for c in s), "v3_fullwidth"


def travessoes(rng: random.Random, s: str) -> tuple[str, str]:
    return "".join(rng.choice(TRAVESSOES) if c == "-" else c for c in s), "v3_travessoes"


def ligaduras(rng: random.Random, s: str) -> tuple[str, str]:
    for a, b in LIGADURAS.items():
        s = s.replace(a, b)
    return s, "v3_ligaduras"


def ocr_cer(rng: random.Random, s: str, cer: float) -> tuple[str, str]:
    """Confusão de glifo + remoção/duplicação/espaço espúrio, com taxa ~`cer`
    SÓ EM LETRAS (dígitos preservados: é o invariante de resolubilidade)."""
    out = []
    for c in s:
        if not c.isalpha() or rng.random() >= cer:
            out.append(c)
            continue
        r = rng.random()
        if r < 0.6 and c in GLIFOS:
            out.append(rng.choice(GLIFOS[c]))
        elif r < 0.7:
            continue                                   # letra perdida
        elif r < 0.8:
            out.append(c + c)                          # letra duplicada
        elif r < 0.9:
            out.append(c + " ")                        # espaço espúrio
        else:
            out.append(c.swapcase())
    return "".join(out), f"v3_cer{int(cer * 100)}"


def intercalar(rng: random.Random, s: str, tipo: str) -> tuple[str, str]:
    """Cabeçalho/rodapé/número de página ou fragmento de OUTRA COLUNA no meio da
    citação — erro de ordem de leitura na extração do PDF."""
    espacos = [i for i, c in enumerate(s) if c == " "]
    if not espacos:
        return s, "v3_intercalar_nada"
    i = rng.choice(espacos)
    if tipo == "pagina":
        p = rng.randint(2, 40)
        lixo = rng.choice(PAGINAS).format(p=p, q=p + rng.randint(1, 20))
    else:
        lixo = rng.choice(COLUNA)
    return s[:i] + "\n" + lixo + "\n" + s[i + 1:], f"v3_intercalar_{tipo}"


def hifenizar_classe(rng: random.Random, s: str) -> tuple[str, str]:
    """Hifenização de fim de linha DENTRO de uma palavra da classe (`Re-\\ncurso`)."""
    palavras = [(i, i + len(w)) for i, w in _palavras(s) if len(w) >= 6 and w.isalpha()]
    if not palavras:
        return s, "v3_hifen_nada"
    a, b = rng.choice(palavras)
    k = rng.randint(a + 2, b - 3)
    return s[:k] + "-\n" + s[k:], "v3_hifen_classe"


def variar_escrita(rng: random.Random, s: str) -> tuple[str, str]:
    """Variações reais de escrita: `nº` -> `n.º`/`nr.`/`núm.`; milhar por espaço."""
    import re
    s2 = re.sub(r"\b[nN][º°o]\.?(?=\s*\d)", lambda m: rng.choice(NROS), s, count=1)
    if rng.random() < 0.5:
        s2 = re.sub(r"(?<=\d)\.(?=\d{3}\b)", " ", s2)
    return s2, "v3_escrita"


def _palavras(s: str):
    import re
    return [(m.start(), m.group()) for m in re.finditer(r"\S+", s)]


FAMILIAS = {
    "homoglifos": lambda rng, s: homoglifos(rng, s),
    "fullwidth": lambda rng, s: fullwidth(rng, s),
    "travessoes": lambda rng, s: travessoes(rng, s),
    "ligaduras": lambda rng, s: ligaduras(rng, s),
    "cer5": lambda rng, s: ocr_cer(rng, s, 0.05),
    "cer15": lambda rng, s: ocr_cer(rng, s, 0.15),
    "cer30": lambda rng, s: ocr_cer(rng, s, 0.30),
    "pagina": lambda rng, s: intercalar(rng, s, "pagina"),
    "coluna": lambda rng, s: intercalar(rng, s, "coluna"),
    "hifen_classe": lambda rng, s: hifenizar_classe(rng, s),
    "escrita": lambda rng, s: variar_escrita(rng, s),
}
