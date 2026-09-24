"""Perturbações por segmento: nível 1 (o ruído do N2 oficial) e nível 2 (extremo).

O nível 2 é o que NÃO faz sentido pedir a regex: letras espaçadas, citação
colada ao texto, soft-hyphen e zero-width dentro do token, quebra de linha a
cada poucos caracteres, OCR pesado em classe e número, caixa aleatória.

Invariante de rotulagem: a perturbação é aplicada ao SEGMENTO (prosa ou
citação) antes de concatenar, então o span da citação é conhecido por
construção. Invariante de resolubilidade: dígito só vira letra pelo mapa de OCR
inversível (`DIG_OCR`), e nenhum dígito é apagado ou inventado — um `real`
continua identificável por quem normaliza OCR.
"""
from __future__ import annotations

import random

#: dígito -> letras que o OCR produz no lugar dele (inversível: cada letra volta a 1 dígito)
DIG_OCR = {"0": "O", "1": "l", "5": "S", "8": "B", "9": "g", "2": "Z", "6": "b"}
LETRA_OCR = [("e", "c"), ("m", "rn"), ("i", "l"), ("ã", "a"), ("ç", "c"), ("é", "e"), ("o", "0"),
             ("u", "ü"), ("n", "ri"), ("rn", "m"), ("E", "F"), ("c", "e"), ("h", "b"), ("í", "i")]
SHY, ZWSP, NBSP = "­", "​", " "


def ocr_prosa(rng: random.Random, s: str, taxa: float, sem_digito: bool = False) -> str:
    """Trocas de OCR em letras. `sem_digito`: nunca produzir dígito (`o`->`0`),
    senão uma citação ganharia um dígito falso e um `real` deixaria de resolver."""
    tabela = [(a, b) for a, b in LETRA_OCR if not (sem_digito and any(c.isdigit() for c in b))]
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isalpha() and rng.random() < taxa:
            for a, b in tabela:
                if s.startswith(a, i):
                    out.append(b)
                    i += len(a)
                    break
            else:
                out.append(ch)
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def nivel1_citacao(rng: random.Random, s: str) -> tuple[str, str | None]:
    """Uma perturbação do tipo que o gabarito oficial N2 mostra (ou nenhuma)."""
    if rng.random() < 0.45:
        return s, None
    op = rng.choice(["dig", "espaco", "hifen", "letra", "art"])
    if op == "dig":
        pos = [i for i, c in enumerate(s) if c in DIG_OCR and 0 < i < len(s) - 1 and s[i - 1].isdigit()]
        if pos:
            i = rng.choice(pos)
            return s[:i] + DIG_OCR[s[i]] + s[i + 1:], "n1_digito"
    if op == "espaco":
        pos = [i + 2 for i in range(len(s) - 2) if s[i].isdigit() and s[i + 1] == "." and s[i + 2].isdigit()]
        if pos:
            i = rng.choice(pos)
            return s[:i] + " " + s[i:], "n1_espaco"
    if op == "hifen":
        pos = [i + 1 for i in range(len(s) // 3, len(s) - 2) if s[i].isdigit() and s[i + 1] == "."]
        if pos:
            i = rng.choice(pos)
            return s[:i] + "-\n" + s[i:], "n1_hifen"
    if op == "art" and s.lower().startswith("art. "):
        return s[:3] + s[4:], "n1_art"
    return ocr_prosa(rng, s, 0.08, sem_digito=True), "n1_letra"


# ------------------------------------------------------------------ nível 2

def _espacar(rng, s):
    # letras e dígitos separados por espaço: "R E s p  1 . 2 3 4"
    return " ".join(s) if rng.random() < 0.5 else "".join(
        c + (" " if c.isalnum() and rng.random() < 0.6 else "") for c in s).rstrip()


def _colar(rng, s):
    return s.replace(" ", "") if rng.random() < 0.7 else s.replace(" ", rng.choice(["", NBSP]))


def _invisiveis(rng, s):
    return "".join(c + (rng.choice([SHY, ZWSP]) if c.isalnum() and rng.random() < 0.25 else "") for c in s)


def _quebras(rng, s):
    out, desde = [], 0
    passo = rng.randint(3, 12)
    for c in s:
        out.append(c)
        desde += 1
        if desde >= passo and c.isalnum():
            out.append(rng.choice(["\n", "-\n", " \n", "\n "]))
            desde, passo = 0, rng.randint(3, 12)
    return "".join(out)


def _ocr_pesado(rng, s):
    s = ocr_prosa(rng, s, 0.25, sem_digito=True)       # letras primeiro: não tocam nos dígitos
    return "".join(DIG_OCR[c] if c in DIG_OCR and rng.random() < 0.3 else c for c in s)


def _caixa(rng, s):
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in s)


def _pontuacao(rng, s):
    tab = {"º": rng.choice(["o", "°", "*", ""]), "/": rng.choice(["/", " / ", "|", "-"]),
           ".": rng.choice([".", ",", " .", "·"])}
    return "".join(tab.get(c, c) if rng.random() < 0.5 else c for c in s)


OPS_N2 = {"espacar": _espacar, "colar": _colar, "invisiveis": _invisiveis, "quebras": _quebras,
          "ocr_pesado": _ocr_pesado, "caixa": _caixa, "pontuacao": _pontuacao}


def nivel2_citacao(rng: random.Random, s: str, ops: tuple[str, ...] = tuple(OPS_N2)) -> tuple[str, str]:
    """1 a 3 operações extremas combinadas."""
    escolhidas = rng.sample(ops, k=min(len(ops), rng.choice([1, 1, 2, 3])))
    # Ordem fixa: caixa e pontuação ANTES do OCR (senão a caixa troca o `S` que
    # era um 5 por `s`, que não volta a dígito); layout (espaçar/colar/invisíveis/
    # quebras) por último, porque não muda caracteres.
    ordem = ["caixa", "pontuacao", "ocr_pesado", "colar", "espacar", "invisiveis", "quebras"]
    escolhidas = sorted(escolhidas, key=ordem.index)
    for op in escolhidas:
        s = OPS_N2[op](rng, s)
    return s.strip() or s, "n2_" + "+".join(escolhidas)


#: Ruído que quebra o NÚMERO para a regex sem apagar dígito: a regra ainda pega a
#: classe e o começo do número (marca parcial), e o resto fica para a cabeça A.
OPS_NUMERO = ("invisiveis", "ocr_pesado", "quebras")


def ruido_no_numero(rng: random.Random, s: str, corte: int) -> tuple[str, str]:
    """Nível 2 só em `s[corte:]` (o número); a classe fica limpa."""
    cauda, op = nivel2_citacao(rng, s[corte:], OPS_NUMERO)
    return s[:corte] + cauda, "num_" + op


def quebrar_linhas(s: str, largura: int, rng: random.Random, jitter: int = 8) -> str:
    """Espaço -> quebra a cada ~largura colunas (1:1, preserva offsets)."""
    chars, col = list(s), 0
    alvo = largura + rng.randint(-jitter, jitter)
    for i, c in enumerate(chars):
        if c == "\n":
            col, alvo = 0, largura + rng.randint(-jitter, jitter)
            continue
        col += 1
        if c == " " and col >= alvo:
            chars[i], col, alvo = "\n", 0, largura + rng.randint(-jitter, jitter)
    return "".join(chars)
