"""Resolução de LEI e SÚMULA — os 18 registros que não são acórdão.

POR QUE ISTO É UM MÓDULO SEPARADO
---------------------------------
Buscar "Súmula 83 do STJ" no texto dos acórdãos devolve dezenas de documentos
que a **mencionam** — nenhum deles é a súmula. Os 18 registros de natureza
``sumula`` e ``dispositivo`` existem justamente para ser o alvo da resolução, e
resolvem por regra própria, não pelo índice de cabeçalho.

A BASE PASSOU A DIZER QUEM ELA É
--------------------------------
Até 15/09/2026 os registros traziam só o conteúdo normativo: ``dispositivo``
começava em ``Art. NNN.`` sem dizer de qual lei, e ``sumula`` trazia o enunciado
sem o número. O mapeamento dos 18 era, por isso, uma tabela escrita à mão aqui.

A versão final do dataset acrescentou uma linha de título a cada um::

    Artigo 896 do Decreto-Lei nº 5.452, de 1º de maio de 1943
    Artigo 5º da Constituição Federal de 1988
    Súmula n. 83 do STJ
    Súmula Vinculante n. 10 do STF

Então a tabela passou a sair da base (`indexar`), como o índice de cabeçalho.
O que continua escrito à mão é só o **nome popular** de cada lei — que é
conhecimento jurídico estável, não característica do dataset: a citação diz
"CPC" e a base diz "Lei nº 13.105, de 16 de março de 2015".

A CHAVE DA LEI É NÚMERO + ANO
-----------------------------
``13105/2015``, ``5452/1943``, ``LC64/1990``, ``CF/1988``. É o que a base
escreve e o que a citação escreve quando não usa o nome popular. Lei nomeada na
citação e ausente dessa tabela significa uma coisa só: o alvo não está na base,
logo a citação é `inventada`. Era o erro mais caro que existia aqui —
``art. 5º da Lei nº 13.105/2015`` resolvia para o art. 5º da **Constituição**,
uma alucinação carimbada como verificada, que a métrica pune em dobro (τ).
Medido em 19 sondas de lei: 15 certas antes, 19 depois.
"""

from __future__ import annotations

import re
import unicodedata

#: Como a citação chama cada lei -> chave da lei na base. Ordem importa: o
#: casamento é pelo padrão mais longo primeiro, senão "CP" casaria dentro de
#: "CPC". A sigla ``CE`` do Código Eleitoral ficou de fora de propósito: é a
#: sigla do Ceará em toda citação com UF, e confundir as duas sairia caro.
NOMES_DE_LEI: list[tuple[str, str]] = [
    (r"c[oó]digo de processo civil|\bncpc\b|\bcpc\b|\bc\.?p\.?c\.?\b", "13105/2015"),
    (r"c[oó]digo de processo penal(?! militar)|\bcpp\b", "3689/1941"),
    (r"c[oó]digo penal militar|\bcpm\b", "1001/1969"),
    (r"c[oó]digo de defesa do consumidor|\bcdc\b", "8078/1990"),
    (r"consolida[cç][aã]o das leis do trabalho|\bclt\b", "5452/1943"),
    (r"c[oó]digo eleitoral", "4737/1965"),
    (r"c[oó]digo civil|\bcc\b", "10406/2002"),
    (r"constitui[cç][aã]o (?:federal|da rep[uú]blica)|\bcf(?:/88)?\b|\bcrfb\b|"
     r"\bcarta magna\b|\blei maior\b|constitui[cç][aã]o", "CF/1988"),
    (r"lei complementar n?[º°o]?\s*64|\blc\s*64\b|lei de inelegibilidade", "LC64/1990"),
]

#: Preenchidos por `indexar`, lendo os registros normativos da base.
SUMULAS: dict[int, tuple[str, int, bool]] = {}   # id -> (tribunal, numero, vinculante)
DISPOSITIVOS: dict[int, tuple[str, str]] = {}    # id -> (artigo, chave_da_lei)

#: O título do registro normativo — a linha que a versão final do dataset
#: acrescentou. Sem ela, `indexar` não reconhece o registro e ele simplesmente
#: não vira alvo; o efeito é `inventada`, nunca um id errado.
_RX_TITULO_SUMULA = re.compile(
    r"^s[uú]mula\s*(vinculante)?\s*n?[º°.]*\s*(\d{1,4})\s*d[oe]\s*(STF|STJ|TST|TSE|STM)",
    re.IGNORECASE)
_RX_TITULO_ARTIGO = re.compile(
    r"^artigos?\s+(\d{1,3}(?:\.\d{3})*|\d{1,4})\s*[º°o]?\s*d[oa]\s+"
    r"(?:(lei\s+complementar|lei|decreto[\s-]*lei)\s*n?[º°.]*\s*([\d.]+)"
    r"|(constitui[cç][aã]o)[^,\n]*)"
    r"[^\n]*?((?:19|20)\d{2})",
    re.IGNORECASE)

#: O número do artigo pode vir com separador de milhar (``art. 1.134``). Capturar
#: só ``\d{1,4}`` pararia no ponto e leria "1.134" como artigo **1** — medido:
#: isso fazia ``art. 1.134 da Lei 13.105/2015`` (inventada) resolver para o
#: art. 1º da LC 64, ou seja, uma alucinação carimbada como verificada.
_RX_ARTIGO = re.compile(
    r"\bart(?:igo)?s?\.?\s*(\d{1,3}(?:\.\d{3})+|\d{1,4})", re.IGNORECASE)
#: O `S` inicial também é vítima do OCR — o goldenset traz `5úmula 211 do
#: STJ` —, e a forma abreviada `Súm. 166` aparece do mesmo jeito. Sem as duas,
#: a súmula não resolvia e uma citação `real` saía como `inventada`.
_RX_SUMULA = re.compile(
    r"\b[s5][uú5](?:mula|m\.)\s*(vinculante\s*)?(?:n?[º°o]?\.?\s*)?(\d{1,4})",
    re.IGNORECASE)
_RX_TRIBUNAL = re.compile(r"\b(STF|STJ|TST|TSE|STM)\b", re.IGNORECASE)
#: A lei citada pelo NÚMERO. ``de 16 de março de 2015`` e ``/2015`` são a mesma
#: coisa, e as duas formas aparecem: a base usa a primeira, a citação a segunda.
_RX_LEI_NUMERO = re.compile(
    r"\b(lei\s+complementar|lei|decreto[\s-]*lei|lc|dl|medida\s+provis[oó]ria|mp)"
    r"\s*n?[º°o]?\.?\s*(\d{1,3}(?:\.\d{3})*)"
    r"(?:\s*/\s*|\s+de\s+\d{1,2}[^\d]{1,14})?((?:19|20)?\d{2})?",
    re.IGNORECASE)

#: A citação nomeia uma lei que a base não tem. Só pode dar `inventada`.
FORA_DA_BASE = "fora-da-base"


def _plano(texto: str) -> str:
    """Minúsculas sem acento — a forma em que os padrões acima são escritos."""
    sem = "".join(c for c in unicodedata.normalize("NFD", texto or "")
                  if unicodedata.category(c) != "Mn")
    return sem.lower()


def _chave(tipo: str, numero: str, ano) -> str:
    """``(Decreto-Lei, 5.452, 1943)`` -> ``5452/1943``; complementar leva ``LC``."""
    prefixo = "LC" if "complementar" in _plano(tipo) else ""
    return f"{prefixo}{numero.replace('.', '')}/{int(ano)}"


def indexar(registros) -> None:
    """Monta `SUMULAS` e `DISPOSITIVOS` lendo o título de cada registro.

    Chamado por `IndiceCanonico.construir`, uma vez, junto com o índice de
    cabeçalho — as duas tabelas saem da mesma base congelada e pela mesma regra:
    ler o que o registro diz de si, em vez de adivinhar pelo conteúdo.
    """
    SUMULAS.clear()
    DISPOSITIVOS.clear()
    for r in registros:
        titulo = (r.cabecalho or "").lstrip().split("\n", 1)[0].strip()
        m = _RX_TITULO_SUMULA.match(titulo)
        if m:
            SUMULAS[r.id_canonico] = (m.group(3).upper(), int(m.group(2)),
                                      bool(m.group(1)))
            continue
        m = _RX_TITULO_ARTIGO.match(titulo)
        if m:
            artigo = m.group(1).replace(".", "").lstrip("0") or "0"
            chave = ("CF/1988" if m.group(4)
                     else _chave(m.group(2) or "", m.group(3) or "", m.group(5)))
            DISPOSITIVOS[r.id_canonico] = (artigo, chave)


def _exigir_tabelas() -> None:
    if not DISPOSITIVOS and not SUMULAS:
        raise RuntimeError(
            "normativos.indexar() não foi chamado: sem as tabelas da base, toda "
            "citação de lei viraria `inventada` em silêncio. Construa o índice "
            "com IndiceCanonico.construir(), que faz a indexação.")


def lei_citada(trecho: str) -> str | None:
    """Chave da lei mencionada no trecho.

    ``None`` quando o trecho não nomeia lei nenhuma — aí o artigo casa só pelo
    número, como antes. `FORA_DA_BASE` quando nomeia uma que a base não tem,
    que é o caso em que a citação só pode ser `inventada`.
    """
    p = _plano(trecho)
    for padrao, chave in NOMES_DE_LEI:
        if re.search(padrao, p):
            return chave
    m = _RX_LEI_NUMERO.search(p)
    if not m:
        return None
    conhecidas = {c for _, c in DISPOSITIVOS.values()}
    ano = m.group(3)
    if ano and len(ano) == 2:
        ano = ("19" + ano) if int(ano) > 30 else ("20" + ano)
    if ano:
        chave = _chave(m.group(1), m.group(2), ano)
        return chave if chave in conhecidas else FORA_DA_BASE
    # Sem o ano, o número sozinho decide — e `LC 64` continua diferente de
    # `Lei 64`, porque o prefixo entra na chave.
    numero = _chave(m.group(1), m.group(2), 0).split("/")[0]
    iguais = {c for c in conhecidas if c.split("/")[0] == numero}
    return iguais.pop() if len(iguais) == 1 else FORA_DA_BASE


def resolver_dispositivo(trecho: str) -> list[int]:
    """Ids canônicos compatíveis com uma citação de artigo de lei.

    Sem a lei, o artigo sozinho é ambíguo por construção (``art. 5º`` existe em
    todo código), e devolver vários candidatos é a resposta correta — vira
    `incompleta`, não um chute.
    """
    _exigir_tabelas()
    m = _RX_ARTIGO.search(trecho or "")
    if not m:
        return []
    artigo = m.group(1).replace(".", "").lstrip("0") or "0"
    chave = lei_citada(trecho)
    if chave == FORA_DA_BASE:
        return []
    return [i for i, (a, c) in DISPOSITIVOS.items()
            if a == artigo and (chave is None or c == chave)]


def resolver_sumula(trecho: str) -> list[int]:
    """Ids canônicos compatíveis com uma citação de súmula.

    ``vinculante`` é discriminante: Súmula Vinculante 10 (STF) não é a Súmula 10
    de tribunal nenhum. Quando o trecho não nomeia o tribunal nem "vinculante",
    o número sozinho pode casar com mais de uma — e aí é `incompleta`.
    """
    _exigir_tabelas()
    m = _RX_SUMULA.search(trecho or "")
    if not m:
        return []
    vinculante = bool(m.group(1))
    numero = int(m.group(2))
    mt = _RX_TRIBUNAL.search(trecho or "")
    tribunal = mt.group(1).upper() if mt else None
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


def resolver(trecho: str) -> tuple[list[int], str]:
    """Resolve um trecho normativo. Devolve `(ids, rota)`.

    A súmula é testada antes do artigo porque uma citação de súmula pode conter
    referência a artigo dentro do enunciado (``Súmula Vinculante 10`` remete ao
    art. 97 da CF), e o artigo casaria errado.
    """
    ids = resolver_sumula(trecho)
    if ids:
        return ids, "sumula"
    ids = resolver_dispositivo(trecho)
    if ids:
        return ids, "dispositivo"
    return [], "nenhuma"


def parece_normativo(trecho: str) -> bool:
    """O trecho fala de lei/súmula? Decide qual resolvedor tentar primeiro."""
    p = _plano(trecho)
    return bool(_RX_SUMULA.search(p) or _RX_ARTIGO.search(p)
                or re.search(r"\blei\s+n|\bdecreto|\bmedida provis", p))
