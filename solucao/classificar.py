"""De span para `real` / `inventada` / `incompleta` — pela cardinalidade.

A REGRA, EM UMA LINHA
--------------------
Quantos registros da base congelada esta citação alcança?

```text
exatamente 1   -> real         (e o id_canonico é aquele)
mais de 1      -> real         (o melhor candidato; ver "empate" abaixo)
nenhum         -> inventada    (o referente não existe na base)
classe errada  -> inventada    (o número existe, mas em processo de outra
                               classe: colisão, não citação)
sem número     -> incompleta   (não tinha como resolver, por construção)
```

`incompleta` é a citação que não permite chegar a uma decisão específica — na
prática, a que não traz número. Quando há número, ele resolve ou não resolve.

**Empate não é dúvida sobre a classe.** Se o número casa com dois registros,
a citação continua sendo `real`: o que está em dúvida é *qual* registro, não
*se* existe. E a aritmética da métrica decide o resto — `real` com id errado
custa um FP; trocar a classe custa FN da esperada **mais** FP da predita.
Medido: tratar empate como `incompleta` custava 0,016 de score final.

POR QUE A CLASSE ERRADA CUSTA DOBRADO
-------------------------------------
A métrica do desafio conta erro de classe como **FN da classe esperada e FP
da predita** (`_acumular_documento`). E há um erro que custa ainda mais:
prever `real` onde o gabarito diz `inventada` alimenta τ, e o score final é
multiplicado por `(1 - 0,5·τ)`. Ou seja, carimbar uma alucinação como
verificada é o erro mais caro do desafio, de longe.

A consequência de projeto é direta: **nenhum caminho chuta `real` quando o
número não casa com nada**. É o único jeito de τ ficar em zero, e τ está em
zero nos dois níveis.

O QUE **NÃO** ESTÁ AQUI
-----------------------
Não há modelo treinado nesta decisão, e isso é deliberado: a base é
congelada (1.016 registros, os mesmos do conjunto cego), então a
cardinalidade é uma consulta exata, não uma previsão. Aprender a estimar o
que dá para consultar seria trocar certeza por probabilidade.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import normativos
from extrair import Span
from indice_cabecalho import (IndiceCanonico, chaves_de_numero, classe_citada,
                              sem_acento)

AQUI = Path(__file__).resolve().parent.parent

#: Confiança por rota, para o bônus de Brier (§ do enunciado: até +10%).
#: São **taxas de acerto medidas**, não graus de convicção inventados — o
#: Brier pune tanto o excesso quanto a falta de confiança, então o valor certo
#: é a frequência com que aquela rota acerta. Recalibrar com
#: `calibrar_confianca.py` depois de cada mudança no extrator.
CONFIANCA = {
    "unico": 0.90,        # número casa com exatamente um registro
    "ambiguo": 0.65,      # número casa com vários
    "sem_alvo": 0.80,     # número não casa com nada: inventada
    "sem_numero": 0.85,   # genérica: incompleta por construção
    "norma_unica": 0.90,
    "norma_ambigua": 0.65,
    "norma_ausente": 0.80,
}

#: Tribunais que aparecem citados; usados para estreitar o candidato.
_TRIBUNAIS = ("STF", "STJ", "TST", "TSE", "STM")


@dataclass(frozen=True)
class Decisao:
    inicio: int
    fim: int
    trecho: str
    tipo: str            # jurisprudencia | lei
    classificacao: str   # real | inventada | incompleta
    id_canonico: int | None
    confianca: float
    rota: str            # de onde veio a decisão, para auditar


def _chaves_da_citacao(trecho: str) -> set[str]:
    """As formas em que este número pode aparecer no índice.

    O índice guarda o número do cabeçalho reduzido a dígitos, porque é a
    forma invariante sob o ruído do nível 2. A citação passa pela **mesma**
    redução, mais duas tolerâncias que o gabarito exigiu:

    * CNJ com sequencial curto preenchido com zeros (`378-82.2016.6.05.0151`);
    * letra trocada por dígito pelo OCR (`21737l8`, `1.528.4S5`).

    Se as duas pontas não normalizarem igual, nada casa e todo `real` vira
    `inventada` — que foi exatamente o que aconteceu em 17 citações.
    """
    return chaves_de_numero(trecho)


def _parecenca(trecho: str, cabecalho: str) -> float:
    """Quanto o cabeçalho do registro se parece com a citação, por palavras.

    Desempata candidatos que compartilham o número. Funciona porque a citação
    quase sempre repete a classe processual do alvo: `AgInt no Recurso
    Especial n° 1.597.443` casa com o cabeçalho `AgInt no RECURSO ESPECIAL N°
    1.597.443 - PR` e não com `AgInt nos EMBARGOS DE DIVERGÊNCIA EM RESP`,
    que só menciona o mesmo número.
    """
    import re

    def palavras(s: str) -> set[str]:
        return {p for p in re.findall(r"[a-z]{3,}", sem_acento(s).lower())}

    a, b = palavras(trecho), palavras(cabecalho[:220])
    return len(a & b) / len(a) if a else 0.0


def _tribunal_citado(trecho: str, contexto: str) -> str | None:
    plano = sem_acento(f"{trecho} {contexto}").upper()
    for t in _TRIBUNAIS:
        if t in plano:
            return t
    return None


def _uf_citada(trecho: str) -> str | None:
    import re

    from indice_cabecalho import UFS

    # Quebra de linha antes do hífen (`\n- PR`) e espaço depois da barra
    # (`/ RJ`) aparecem no gabarito; exigir o hífen colado perdia a UF e com
    # ela a desambiguação, jogando um `real` em `incompleta`.
    m = re.search(r"[-/(]\s*([A-Z]{2})\s*\)?\s*$", trecho.strip())
    return m.group(1) if m and m.group(1) in UFS else None


def classificar(
    span: Span, indice: IndiceCanonico, texto: str = "", *, janela: int = 90
) -> Decisao:
    """A decisão para um span, com o id canônico quando houver exatamente um."""
    contexto = texto[max(0, span.inicio - janela) : span.fim + janela] if texto else ""

    # --- normas: súmula e dispositivo resolvem por regra própria -----------
    if span.familia == "normativa" or normativos.parece_normativo(span.trecho):
        ids, rota = normativos.resolver(span.trecho)
        if len(ids) == 1:
            return Decisao(span.inicio, span.fim, span.trecho, "lei", "real",
                           ids[0], CONFIANCA["norma_unica"], f"norma:{rota}:unica")
        if len(ids) > 1:
            return Decisao(span.inicio, span.fim, span.trecho, "lei", "incompleta",
                           None, CONFIANCA["norma_ambigua"], f"norma:{rota}:ambigua")
        return Decisao(span.inicio, span.fim, span.trecho, "lei", "inventada",
                       None, CONFIANCA["norma_ausente"], f"norma:{rota}:ausente")

    # --- genérica: sem número, não resolve por definição --------------------
    if span.familia == "generica":
        return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                       "incompleta", None, CONFIANCA["sem_numero"], "generica")

    # --- identificada: a cardinalidade decide ------------------------------
    chaves = _chaves_da_citacao(span.trecho)
    if not chaves:
        return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                       "incompleta", None, CONFIANCA["sem_numero"], "sem_numero")

    tribunal = _tribunal_citado(span.trecho, contexto)
    uf = _uf_citada(span.trecho)
    vistos: dict[int, object] = {}
    for chave in chaves:
        for r in indice.candidatos(chave, tribunal=tribunal, uf=uf):
            vistos.setdefault(r.id_canonico, r)
    cands = list(vistos.values())
    classe = classe_citada(span.trecho)
    if cands and classe:
        mesma = [r for r in cands if r.classe == classe]
        if mesma:
            # Desempate: o número casa com dois registros e a citação diz qual
            # deles é. `AgInt no REsp 1.599.372` é o recurso especial, não os
            # embargos de divergência de mesmo número.
            cands = mesma
        elif all(r.classe for r in cands) and all(len(c) < 6 for c in chaves):
            # O número existe na base, mas em processo de OUTRA classe: com
            # número curto isso é colisão, não citação — `RHC 76.532` caindo
            # na `Rcl 76.532` do STF. Medido: 10 falsos `real` em 2.000
            # citações de número sorteado viram zero. A regra vale só para
            # número curto: o CNJ de 20 dígitos não colide por acaso, e lá a
            # classe citada pode divergir da do cabeçalho sem que a citação
            # esteja errada.
            return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                           "inventada", None, CONFIANCA["sem_alvo"],
                           "numero:classe_incompativel")
    if len(cands) == 1:
        return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                       "real", cands[0].id_canonico, CONFIANCA["unico"], "numero:unico")
    if len(cands) > 1:
        # Empate NÃO vira `incompleta`. A aritmética da métrica é explícita:
        # `real` com id errado custa **um FP de real e nenhum FN**, enquanto
        # trocar a classe custa FN da esperada **mais** FP da predita. Com dois
        # candidatos, escolher um dá 50% de acerto contra 0% garantido de errar
        # duas vezes.
        #
        # E não alimenta τ: τ conta `inventada` prevista como `real`, e uma
        # citação que casa com registro da base não é inventada — a ambiguidade
        # aqui é entre dois registros que existem, não entre existir e não.
        melhor = max(cands, key=lambda r: _parecenca(span.trecho, r.cabecalho))
        return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                       "real", melhor.id_canonico, CONFIANCA["ambiguo"],
                       "numero:ambiguo")
    return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                   "inventada", None, CONFIANCA["sem_alvo"], "numero:sem_alvo")


def indice_padrao() -> IndiceCanonico:
    return IndiceCanonico(AQUI / "desafio1_bracis.db").construir()
