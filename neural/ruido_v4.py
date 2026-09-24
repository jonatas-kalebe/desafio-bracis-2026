"""Ruído v4: artefatos de CONVERSÃO de documento (HTML raspado, PDF->Markdown,
pdftotext) que o v3 não cobre.

* entidades HTML não decodificadas (`n&ordm; 1.234`, `&nbsp;`, `&#8211;`) — texto
  raspado de página web;
* ênfase Markdown dos conversores PDF->MD (`**REsp** nº 1.234`, `_AgInt_`);
* quebra de página do pdftotext (form feed `\\f`) e separadores Unicode de linha;
* ordinais sobrescritos (`nᵒ`, `n˚`) e chamadas de nota de rodapé coladas
  (`1.234/SP¹`, `1.234/SP[12]`).

Dígito nunca muda (invariante de resolubilidade).
"""
from __future__ import annotations

import random
import re

ENTIDADES = {"º": ["&ordm;", "&#186;"], "°": ["&deg;", "&#176;"], " ": ["&nbsp;", "&#160;"],
             "-": ["&#8211;", "&ndash;"], "ç": ["&ccedil;"], "ã": ["&atilde;"], "é": ["&eacute;"]}
SOBRESCRITOS = "¹²³⁴⁵⁶⁷⁸⁹"


def entidades(rng: random.Random, s: str) -> tuple[str, str]:
    out = [rng.choice(ENTIDADES[c]) if c in ENTIDADES and rng.random() < 0.7 else c for c in s]
    return "".join(out), "v4_entidades"


def markdown(rng: random.Random, s: str) -> tuple[str, str]:
    """Ênfase em volta da classe (palavras antes do primeiro dígito) ou do número."""
    m = re.search(r"\d", s)
    if not m or m.start() < 2:
        return s, "v4_md_nada"
    classe = s[:m.start()].rstrip(" nº°Nº.")
    k = len(classe)
    marca = rng.choice(["**", "*", "_", "__"])
    if rng.random() < 0.5:
        return f"{marca}{classe}{marca}{s[k:]}", "v4_md_classe"
    return f"{s[:m.start()]}{marca}{s[m.start():]}{marca}", "v4_md_numero"


def quebra_pagina(rng: random.Random, s: str) -> tuple[str, str]:
    espacos = [i for i, c in enumerate(s) if c == " "]
    if not espacos:
        return s, "v4_pagina_nada"
    i = rng.choice(espacos)
    return s[:i] + rng.choice(["\f", "\n\f", " ", " ", "\u0085"]) + s[i + 1:], "v4_quebra"


def ordinais(rng: random.Random, s: str) -> tuple[str, str]:
    return re.sub(r"(?<=[nN])[º°]", lambda _: rng.choice(["ᵒ", "˚", "º", "ᵒ."]), s), "v4_ordinal"


def nota(rng: random.Random, s: str) -> tuple[str, str]:
    return s + rng.choice([rng.choice(SOBRESCRITOS), f"[{rng.randint(1, 40)}]", f"({rng.randint(1, 9)})"]), "v4_nota"


FAMILIAS = {
    "entidades": entidades,
    "markdown": markdown,
    "quebra_pagina": quebra_pagina,
    "ordinais": ordinais,
    "nota": nota,
}
