"""De span para `real` / `inventada` / `incompleta` — pela cardinalidade.

A REGRA, EM UMA LINHA
--------------------
Quantos registros da base congelada esta citação alcança?

```text
exatamente 1   -> real         (e o id_canonico é aquele)
mais de 1      -> real         (o melhor candidato; ver "empate" abaixo)
nenhum         -> inventada    (o referente não existe na base)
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

import re
from dataclasses import dataclass
from pathlib import Path

import normativos
from extrair import Span
from indice_cabecalho import IndiceCanonico, chaves_de_numero, sem_acento

AQUI = Path(__file__).resolve().parent.parent

#: Confiança por rota, para o bônus de Brier (§ do enunciado: até +10%).
#: São **taxas de acerto medidas**, não graus de convicção inventados — o
#: Brier pune tanto o excesso quanto a falta de confiança, então o valor certo
#: é a frequência com que aquela rota acerta. Recalibrar com
#: `calibrar_confianca.py` depois de cada mudança no extrator.
CONFIANCA = {
    "unico": 0.90,        # número casa com exatamente um registro
    "ambiguo": 0.65,      # número casa com vários
    "desempatado": 0.97,  # vários pelo número, UM pela classe escrita na citação
    "borda": 0.80,        # só a hipótese de borda do OCR achou (um) registro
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

    a = {p for p in re.findall(r"[a-z]{3,}", sem_acento(trecho).lower())}
    # O cabeçalho vem com palavras coladas pela extração (`AgInt nosEMBARGOS DE
    # DIVERGÊNCIA`): procurar cada palavra da citação no cabeçalho SEM espaços.
    compacto = re.sub(r"[^a-z]", "", sem_acento(cabecalho[:220]).lower())
    return sum(p in compacto for p in a) / len(a) if a else 0.0


def _tribunal_citado(trecho: str, contexto: str) -> str | None:
    plano = sem_acento(f"{trecho} {contexto}").upper()
    for t in _TRIBUNAIS:
        if t in plano:
            return t
    # Nome por extenso (`Superior Tribunal de Justiça`) — mesma referência.
    return normativos.tribunal_citado(f"{trecho} {contexto}")


#: Tribunal colado depois do span. O conectivo é opcional (o span neural às
#: vezes já leva o `do`) e o nome por extenso atravessa quebra de linha
#: (`do Superior\nTribunal de Justiça`).
_RX_TRIB_SUFIXO = re.compile(
    r"\s*\)?\s*,?\s*(?:(?:d[oa]|no|na|pelo|pela)\s+)?((?:STF|STJ|TST|TSE|STM)\b|(?:Supremo|Superior|Tribunal)[^,.;]{0,40})",
    re.IGNORECASE)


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
        if rota == "dispositivo_sem_lei":
            # Artigo sem lei identificável: existe referência, falta o diploma.
            return Decisao(span.inicio, span.fim, span.trecho, "lei", "incompleta",
                           None, CONFIANCA["norma_ambigua"], "norma:dispositivo_sem_lei:ambigua")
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
        # OCR extremo pode esconder TODO o número atrás de letras (`n° B b.415`):
        # a leitura agressiva é o último recurso antes de declarar "sem número".
        from indice_cabecalho import chaves_agressivas
        if not chaves_agressivas(span.trecho):
            return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                           "incompleta", None, CONFIANCA["sem_numero"], "sem_numero")

    tribunal = _tribunal_citado(span.trecho, contexto)
    # Tribunal escrito na PRÓPRIA citação é evidência forte: contradição com o
    # registro elimina o candidato. Visto só no contexto, é fraco.
    # O tribunal colado DEPOIS do número (`Rcl 61.865 do STJ`) fica fora do span
    # pela convenção oficial de borda, mas é da citação, não do contexto.
    sufixo = texto[span.fim:span.fim + 45] if texto else ""
    m_suf = _RX_TRIB_SUFIXO.match(sufixo)
    trecho_trib = re.sub(r"\s+(?:d[oa]|no|na)\s*$", "", span.trecho)   # `…0000 do` (span neural)
    proprio = _tribunal_citado(trecho_trib + (" " + " ".join(m_suf.group(1).split()) if m_suf else ""), "")
    estrito = tribunal is not None and proprio == tribunal
    if proprio and proprio != tribunal:
        tribunal, estrito = proprio, True
    uf = _uf_citada(span.trecho)
    vistos: dict[int, object] = {}
    usadas = set(chaves)
    for chave in chaves:
        for r in indice.candidatos(chave, tribunal=tribunal, uf=uf, tribunal_estrito=estrito):
            vistos.setdefault(r.id_canonico, r)
    cands = list(vistos.values())
    if not cands:
        # Recurso para OCR extremo (letra de OCR isolada na borda do número):
        # só quando a leitura conservadora não achou nada, e só chave de 5+ dígitos.
        from indice_cabecalho import chaves_agressivas
        for chave in chaves_agressivas(span.trecho) - chaves:
            usadas.add(chave)
            for r in indice.candidatos(chave, tribunal=tribunal, uf=uf, tribunal_estrito=estrito):
                vistos.setdefault(r.id_canonico, r)
        cands = list(vistos.values())
    if not cands:
        # ÚLTIMO recurso: letra de OCR na borda do número (ambígua de verdade).
        # Só vale com UM registro casando — senão continua `inventada`.
        from indice_cabecalho import leituras_de_borda
        borda: dict[int, object] = {}
        for chave in leituras_de_borda(span.trecho) - usadas:
            for r in indice.candidatos(chave, tribunal=tribunal, uf=uf, tribunal_estrito=estrito):
                borda.setdefault(r.id_canonico, r)
        if len(borda) == 1:
            r = next(iter(borda.values()))
            return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                           "real", r.id_canonico, CONFIANCA["borda"], "numero:borda")
    if len(cands) > 1:
        # O número citado é o dos AUTOS de um registro e só aparece no cabeçalho
        # de outro (processo conexo, origem): o dono do número vence.
        donos = [r for r in cands if getattr(r, "principal", None) in usadas]
        if donos:
            cands = donos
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
        from classes import cadeia, semelhanca
        cad = cadeia(span.trecho)
        notas = sorted(((semelhanca(cad, r.cadeia), _parecenca(span.trecho, r.cabecalho), r)
                        for r in cands), key=lambda x: (x[0], x[1]), reverse=True)
        melhor = notas[0][2]
        # DESEMPATADO pela classe: a CADEIA canônica de classes da citação é igual
        # à de exatamente UM candidato (`AgInt no REsp 1.597.443` = agravo interno,
        # recurso especial; o outro registro é agravo interno, embargos de
        # divergência, recurso especial). O número é ambíguo, a citação não.
        # Cadeias iguais em mais de um registro, ou nenhuma igual: `ambiguo`.
        # (Saco de palavras foi REPROVADO: a sigla `REsp` só aparecia no cabeçalho
        # errado, que escreve `…EM RESP`, e o certo escreve `RECURSO ESPECIAL`.)
        if cad and sum(n[0] == 1.0 for n in notas) == 1:
            return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                           "real", melhor.id_canonico, CONFIANCA["desempatado"],
                           "numero:desempatado")
        return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                       "real", melhor.id_canonico, CONFIANCA["ambiguo"],
                       "numero:ambiguo")
    return Decisao(span.inicio, span.fim, span.trecho, "jurisprudencia",
                   "inventada", None, CONFIANCA["sem_alvo"], "numero:sem_alvo")


def indice_padrao() -> IndiceCanonico:
    try:
        from caminhos import banco
    except ImportError:
        from .caminhos import banco
    return IndiceCanonico(banco()).construir()
