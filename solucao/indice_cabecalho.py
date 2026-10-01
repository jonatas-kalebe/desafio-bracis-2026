"""Índice de cabeçalho da base canônica — o que separa *ser* o processo de *citá-lo*.

O PROBLEMA QUE ESTE MÓDULO RESOLVE
----------------------------------
O FTS devolve qualquer documento que **mencione** o número, e acórdãos citam uns
aos outros o tempo todo: buscar ``"1.276.977"`` traz seis documentos do STF e
**nenhum deles é** o RE 1.276.977 — todos apenas o citam. Resolver citação pelo
FTS, portanto, erra por construção.

O sinal que separa os dois casos é a **posição**: no documento que É o processo,
o número está no cabeçalho; nos que apenas citam, ele está no corpo. Em vez de
usar um limiar de posição (frágil), aqui se faz o *parsing* do cabeçalho, que
tem formato estável por tribunal, e se constrói um índice ``chave -> registro``
uma vez, offline. Consultar vira busca em dicionário.

A CHAVE É O NÚMERO EM DÍGITOS PUROS
-----------------------------------
O ruído do nível 2 varia a superfície (``1.741.784`` / ``1741784`` /
``1.741. 784``), mas o enunciado garante que **um dígito nunca é trocado por
outro dígito** — do contrário a identidade da citação mudaria. Logo a sequência
de dígitos é invariante sob todo o ruído aplicado, e é ela que serve de chave.

Duas famílias de número convivem:

* **curto** — ``1.741.784``, ``76.532``: identificador sequencial do tribunal.
* **CNJ** — ``7000380-08.2023.7.00.0000``: 20 dígitos, com semântica própria.

As duas viram string de dígitos. O CNJ é reconhecível pelo comprimento (20).
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

#: Janela inicial para extrair metadados em formatos de cabeçalho curto. No
#: TST, os autos proprios sao extraidos separadamente apos "Vistos...".
JANELA_CABECALHO = 2400

#: Comprimento do número CNJ em dígitos.
DIGITOS_CNJ = 20

UFS = {
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS",
    "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC",
    "SP", "SE", "TO",
}

#: O STF escreve a UF por extenso no cabeçalho ("RIO DE JANEIRO"), e a citação
#: usa a sigla. Sem este mapa, todo acórdão do STF ficaria sem UF no índice.
UF_POR_EXTENSO = {
    "ACRE": "AC", "ALAGOAS": "AL", "AMAPA": "AP", "AMAZONAS": "AM",
    "BAHIA": "BA", "CEARA": "CE", "DISTRITO FEDERAL": "DF",
    "ESPIRITO SANTO": "ES", "GOIAS": "GO", "MARANHAO": "MA",
    "MATO GROSSO": "MT", "MATO GROSSO DO SUL": "MS", "MINAS GERAIS": "MG",
    "PARA": "PA", "PARAIBA": "PB", "PARANA": "PR", "PERNAMBUCO": "PE",
    "PIAUI": "PI", "RIO DE JANEIRO": "RJ", "RIO GRANDE DO NORTE": "RN",
    "RIO GRANDE DO SUL": "RS", "RONDONIA": "RO", "RORAIMA": "RR",
    "SANTA CATARINA": "SC", "SAO PAULO": "SP", "SERGIPE": "SE",
    "TOCANTINS": "TO",
}

_RX_CNJ = re.compile(r"\d{7}[-\s]*\d{2}[.\s]*\d{4}[.\s]*\d[.\s]*\d{2}[.\s]*\d{4}")
#: Número "curto" com pontuação de milhar: 1.741.784, 76.532, 310-76 não entra.
_RX_CURTO = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")
#: Número curto sem pontuação, com pelo menos 4 dígitos (evita "art. 5").
_RX_CURTO_CRU = re.compile(r"\b\d{4,9}\b")


def sem_acento(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )


def digitos(texto: str) -> str:
    """Só os dígitos. É a forma invariante sob todo o ruído do nível 2."""
    return re.sub(r"\D", "", texto or "")


#: CNJ com a parte sequencial **curta**. O padrão canônico tem 7 dígitos antes
#: do hífen, mas o texto raramente traz os zeros à esquerda: a Justiça
#: Eleitoral escreve `378-82.2016.6.05.0151` e o TST escreve
#: `3400-05.2011.5.21.0009`. Sem preencher, esses números não batem com nada.
#: Medido: eram **17 das 33 citações erradas**, todas `real` viradas
#: `inventada` — o número existia na base e não era encontrado.
#: O hífen também pode aparecer entre os campos: é a hifenização de fim de linha
#: do nível 2 (`0600216-46.2020-\n.6.14.0022`, citação `real` do gabarito oficial).
#: E a própria base traz espaço solto DENTRO de um campo (`Nº 1-19. 201
#: 7.6.18.0021`, cabeçalho de acórdão do TSE): sem aceitá-lo, o registro ficava
#: sem número no índice e a citação correta saía `inventada`.
#: O sequencial também aparece com ponto de milhar (`7.000.821-57.2021.7.00.0000`).
#: Vírgula no lugar de ponto entre campos (`78,2013`) também é ruído de OCR.
_RX_CNJ_FLEX = re.compile(
    r"(\d(?:[ .]?\d){0,6})[-\s]*(\d ?\d)[-.,\s]*(\d(?: ?\d){3})[-.,\s]*(\d)[-.,\s]*"
    r"(\d ?\d)[-.,\s]*(\d(?: ?\d){3})"
)

# Nos acórdãos do TST a ementa pode vir antes da identificação dos autos.
# A fórmula abaixo aponta para o processo JULGADO por este registro, ao
# contrário dos muitos números de precedentes citados no voto.
_RX_TST_VISTOS = re.compile(r"\bVistos,?\s+relatados\s+e\s+discutidos\b", re.I)
#: A cadeia de classe vem com espaço solto em volta do hífen na própria base
#: (`TST-ED- RR-84200-…`, `TST-AgR-E- ED-ED-RR-1660-…`); exigir a cadeia colada
#: deixava 8 dos 198 acórdãos do TST sem número próprio.
_RX_TST_AUTOS = re.compile(
    r"\bTST\s*[-–]\s*(?:[A-Za-z]{1,6}\s*[-–]\s*){1,7}"
    r"\d{1,7}\s*[-–]\s*\d{2}[.\s]*\d{4}[.\s]*5[.\s]*\d{2}[.\s]*\d{4}",
    re.I,
)

#: Letra que o OCR troca por dígito. Vista no goldenset de nível 2:
#: `21737l8`, `1.528.4S5`, `1.45g.779`, `170076O`.
_LETRA_POR_DIGITO = {
    "l": "1", "I": "1", "i": "1", "|": "1",
    "O": "0", "o": "0", "D": "0",
    "S": "5", "s": "5",
    "g": "9", "q": "9",
    "B": "8", "b": "6",
    "Z": "2", "z": "2",
}


def _letra(ch: str) -> bool:
    """Letra de PALAVRA. `º`/`ª`/`°` são "letras" para o Python, mas no `nº` que
    precede o número elas não fazem da letra de OCR seguinte parte de uma
    palavra (`nºS61-73` = nº 561-73)."""
    return ch.isalpha() and ch not in "ºª°"


def _consertar_ocr_em_numero(texto: str) -> str:
    """Troca letra por dígito **só quando ela está cercada de dígitos**.

    A restrição é o que impede de destruir o nome da classe: em
    `AgInt no RESP 21737l8`, o `l` do meio do número vira `1` e o `I` de
    `AgInt` fica onde está. Sem ela, `RESP` viraria `RE5P`.
    """
    saida = list(texto)
    for i, c in enumerate(saida):
        if c not in _LETRA_POR_DIGITO:
            continue
        antes = texto[i - 1] if i else ""
        depois = texto[i + 1] if i + 1 < len(texto) else ""
        # `|` também é a barra lida torta (`567|SP`): só vale 1 entre dois dígitos.
        # Letra encostada num dígito SÓ DE UM LADO precisa estar solta do outro:
        # em texto colado, o `l` de `aPl70O015S` e o `o` de `Instrumento06O3354`
        # são da PALAVRA — virar dígito inventava um dígito a mais no número.
        entre = antes.isdigit() and depois.isdigit()
        um_lado = (antes.isdigit() and not _letra(depois)) or (depois.isdigit() and not _letra(antes))
        if (c == "|" and entre) or (c != "|" and (entre or um_lado)):
            saida[i] = _LETRA_POR_DIGITO[c]
    return "".join(saida)


def consertar_ocr_agressivo(texto: str) -> str:
    """Segunda passada, só como RECURSO (ver `classificar`): letra de OCR ISOLADA —
    sem letra de um lado nem do outro — que encosta num dígito através de no máximo
    um separador (`l.234`, `,S 67`, `2O13`). É o que o ruído extremo produz e a
    passada conservadora não cobre. `/SP` fica intacto: o `S` encosta no `P`."""
    sep = ".,-/| "
    letras = {k: v for k, v in _LETRA_POR_DIGITO.items() if k != "|"}
    s = texto
    while True:
        n, saida = len(s), list(s)

        def digito_perto(j: int, passo: int) -> bool:
            # dígito logo ali, ou depois de até 2 separadores (`l .2`, `S, 6`)
            for _ in range(3):
                if not 0 <= j < n:
                    return False
                if s[j].isdigit():
                    return True
                if s[j] not in sep:
                    return False
                j += passo
            return False

        i = 0
        while i < n:
            if s[i] not in letras:
                i += 1
                continue
            j = i                            # sequência de letras de OCR (`Sb`, `lO`)
            while j < n and s[j] in letras:
                j += 1
            isolada = not (i and _letra(s[i - 1])) and not (j < n and _letra(s[j]))
            if isolada and (digito_perto(i - 1, -1) or digito_perto(j, +1)):
                for k in range(i, j):
                    saida[k] = letras[s[k]]
            i = j
        novo = "".join(saida)
        if novo == s:
            return s
        s = novo


_RX_UF_FINAL = re.compile(r"[/|(\-–]\s*([A-Za-z])\s*([A-Za-z])\s*\)?\s*$")


def sem_uf_final(texto: str) -> str:
    """Tira a UF do fim (`/SP`, `|D F`, `(P R)`): letra de UF não é dígito de OCR
    (`Zb700|D F` lia o `D` como 0 e o número ganhava um dígito)."""
    m = _RX_UF_FINAL.search(texto or "")
    if m and (m.group(1) + m.group(2)).upper() in UFS:
        return texto[:m.start()]
    return texto


def leituras_de_borda(texto: str) -> set[str]:
    """ÚLTIMO recurso: hipóteses para letra de OCR na BORDA do número, onde a
    leitura é ambígua de verdade (`ReclaMAÇÃob8.2Z9`: o `b` é o 6 colado na
    palavra; `Rc l41.383`: o `l` é o fim de `Rcl` colado no número).
    (a) converter também a letra de borda grudada numa palavra;
    (b) descartar toda letra de OCR que não esteja ENTRE dois dígitos.
    Só chaves de 5+ dígitos; quem usa (`classificar`) exige candidato ÚNICO."""
    t = sem_uf_final(texto or "")
    letras = "".join(k for k in _LETRA_POR_DIGITO if k != "|")
    a = re.sub(rf"(?<=\d)[{letras}]|[{letras}](?=\d)", lambda m: _LETRA_POR_DIGITO[m.group()], t)
    # (b) a partir do texto CRU: tira as letras de borda, depois converte só as
    # que ficaram entre dígitos
    sem_borda = re.sub(rf"(?<![\d{letras}])[{letras}]+(?=\d)|(?<=\d)[{letras}]+(?![\d{letras}])", "", t)
    b = re.sub(rf"(?<=\d)[{letras}](?=\d)", lambda m: _LETRA_POR_DIGITO[m.group()], sem_borda)
    saida = set()
    for v in (a, b):
        d = chave_cnj(v) or digitos(v)
        if len(d) >= 5:
            saida.add(d)
    return saida


def chaves_agressivas(texto: str) -> set[str]:
    """Chaves do número após a passada agressiva — só as de 5+ dígitos."""
    v = consertar_ocr_agressivo(_consertar_ocr_em_numero(sem_uf_final(texto or "")))
    if (c := chave_cnj(v)):
        return {c}
    d = digitos(v)
    return {d} if len(d) >= 5 else set()


def chave_cnj(texto: str) -> str | None:
    """CNJ em 20 dígitos, com a parte sequencial preenchida com zeros."""
    m = _RX_CNJ_FLEX.search(texto or "")
    if not m:
        return None
    seq, dv, ano, jus, trib, org = (g.replace(" ", "").replace(".", "") for g in m.groups())
    return f"{int(seq):07d}{dv}{ano}{jus}{trib}{org}"


def chaves_de_numero(texto: str) -> set[str]:
    """Todas as formas em que este número pode ser procurado no índice.

    Devolver várias chaves é deliberado: uma chave a mais custa, no pior caso,
    um candidato extra (que vira `incompleta`); uma chave a menos custa um
    `real` perdido, que é o erro mais caro depois de τ.
    """
    variantes = [v for v in (texto, _consertar_ocr_em_numero(texto or "")) if v]

    # O CNJ, quando existe, e a forma mais especifica que ha: 20 digitos com
    # tribunal e orgao embutidos. Buscar tambem pela forma crua ao lado dele
    # so acrescenta candidato de numero curto que colide por acaso -- medido:
    # criou 4 `numero:ambiguo` que eram `real`, ou seja, a tolerancia a mais
    # custou exatamente o que a tolerancia a menos tinha custado.
    cnjs = {c for v in variantes if (c := chave_cnj(v))}
    if cnjs:
        return cnjs

    chaves: set[str] = set()
    # Se o conserto de OCR achou dígitos que a leitura crua perdeu (`4l.357`), a
    # leitura crua está MUTILADA (`4357`, que casa com outro registro): fora.
    if len(variantes) == 2 and len(digitos(variantes[1])) > len(digitos(variantes[0])):
        variantes = variantes[1:]
    for v in variantes:
        d = digitos(v)
        if len(d) >= 4:
            chaves.add(d)
        # O MAIOR aglomerado numérico também é chave: o OCR põe dígitos em
        # palavras da classe (`AgInt n0s EDcl n0 AREsp 187b640` — o `0` de
        # `n0s` grudava no número e o `real` virava `inventada`).
        # Só quando o aglomerado é o GROSSO dos dígitos (>= 60%, 5+): num CNJ
        # com OCR pesado o maior pedaço cru é `0005`, que casa com meio índice.
        # Com e sem atravessar espaço: `REsp 1.741. 784` é um número só, mas em
        # `AgInl n RM5 68676` o `5` é o `S` da classe lido pelo OCR.
        for rx in (r"\d(?:[\d.\-/]|\s(?=\d))*", r"\d[\d.\-/]*"):
            grupos = [digitos(g) for g in re.findall(rx, v)]
            if grupos and len(maior := max(grupos, key=len)) >= 5 and len(maior) >= 0.6 * len(d):
                chaves.add(maior)
        # Dígito espúrio ANTES do `nº` (`AgIt na 5S nº 3.078`: o `SS` da classe
        # lido `5S`): o que vem depois do último `nº` é o número.
        m = None
        for m in re.finditer(r"\b(?:n|ri|rn)[º°o]\.?\s*(?=\d)|\bN[º°o]\.?\s*(?=\d)", v):
            pass
        if m and digitos(v[:m.start()]):
            depois = digitos(v[m.end():])
            if len(depois) >= 4:
                chaves.add(depois)
    return chaves


def numero_proprio_tst(texto: str) -> str | None:
    """CNJ dos autos julgados no TST, mesmo apos uma ementa longa.

    A busca fica restrita ao trecho imediatamente posterior à fórmula de
    abertura. Procurar no corpo inteiro confundiria o processo deste acórdão
    com os precedentes que ele cita.
    """
    abertura = _RX_TST_VISTOS.search((texto or "")[:15000])
    if abertura is None:
        return None
    caso = _RX_TST_AUTOS.search(texto, abertura.end(), abertura.end() + 1000)
    return chave_cnj(caso.group()) if caso else None


def autos_tst(texto: str) -> str | None:
    """O identificador colado dos autos julgados (`TST-ED-E-ED-RR-41200-79…`)."""
    abertura = _RX_TST_VISTOS.search((texto or "")[:15000])
    if abertura is None:
        return None
    caso = _RX_TST_AUTOS.search(texto, abertura.end(), abertura.end() + 1000)
    return caso.group() if caso else None


@dataclass
class Registro:
    documento_id: str
    id_canonico: int
    tribunal: str | None
    ano: int | None
    relator: str | None
    natureza: str
    tipo: str
    #: Números encontrados no CABEÇALHO, em dígitos puros. É a chave de junção.
    numeros: set[str] = field(default_factory=set)
    numero_proprio: str | None = None
    uf: str | None = None
    cabecalho: str = ""
    #: Cadeia canônica de classes dos autos (`classes.cadeia`), para desempatar
    #: registros que dividem o número (decisões diferentes do mesmo processo).
    cadeia: tuple = ()
    #: Chave do número dos AUTOS (1º número do cabeçalho; no TST, o próprio).
    principal: str | None = None


_RX_DATA = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_RX_NUM_PRINCIPAL = re.compile(r"\d(?:[\d.\-/ ]*\d){3,}")


def numero_principal(cabecalho: str) -> tuple[str | None, int]:
    """(chave, posição do fim) do 1º número de 4+ dígitos do cabeçalho — datas
    fora. É o número DOS AUTOS; os que aparecem depois são de outros processos
    (conexos, origem, precedentes)."""
    t = _RX_DATA.sub(lambda m: " " * len(m.group()), cabecalho or "")
    m = _RX_NUM_PRINCIPAL.search(t)
    if not m:
        return None, 0
    trecho = t[m.start():m.start() + 40]
    return (chave_cnj(trecho) or digitos(m.group())), m.end()


def _uf_do_cabecalho(cabecalho: str) -> str | None:
    """UF do cabeçalho, aceitando sigla (``- PR``, ``/DF``) e nome por extenso.

    Procura PRIMEIRO logo depois do número dos autos. A sigla não pode vir
    colada numa palavra: `EXIGINDO-SE` (pronome, na ementa) virava Sergipe num
    acórdão de Canindé - CEARÁ."""
    plano = sem_acento(cabecalho).upper()
    _, fim = numero_principal(cabecalho)
    janelas = ([plano[fim:fim + 120]] if fim else []) + [plano]
    for jan in janelas:
        m = re.search(r"(?<![A-Z])[-/(]\s*([A-Z]{2})\b", jan)
        if m and m.group(1) in UFS:
            return m.group(1)
        # STF/TSE: nome do estado por extenso, logo após o número.
        for nome, sigla in sorted(UF_POR_EXTENSO.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"\b{re.escape(nome)}\b", jan):
                return sigla
    return None


#: Onde termina o CABEÇALHO e começa o corpo (ementa, relatório, voto,
#: decisão). Medido na base v2 (23/09/2026): STF, STJ e STM trazem o marcador
#: em 593 de 599 acórdãos, por volta dos 400-700 caracteres, e o número dos
#: próprios autos vem sempre ANTES dele. Depois dele vêm os precedentes citados
#: na ementa — que a janela fixa de 2.400 caracteres indexava como se fossem o
#: número do próprio processo, ligando uma citação ao acórdão que a CITA.
_RX_INICIO_CORPO = re.compile(
    r"\bE\s?M\s?E\s?N\s?T\s?A\b|\bR\s?E\s?L\s?A\s?T\s?[ÓO]\s?R\s?I\s?O\b"
    r"|\bVistos,?\s+relatados|\bDECIS[ÃA]O\s*:|\bV\s?O\s?T\s?O\b",
    re.IGNORECASE)


def cabecalho_proprio(inicio_do_texto: str) -> str | None:
    """O trecho antes do corpo, ou ``None`` se não há marcador de corpo."""
    m = _RX_INICIO_CORPO.search(inicio_do_texto)
    return inicio_do_texto[:m.start()] if m and m.start() >= 30 else None


def _numeros_do_cabecalho(cabecalho: str) -> set[str]:
    """Números do cabeçalho, em dígitos puros.

    Colhe as três formas e deixa a desambiguação para o resolvedor: um número a
    mais no índice custa um candidato extra (que vira `incompleta`), enquanto um
    número a menos custa um `real` perdido — e o segundo erro é mais caro.
    """
    achados: set[str] = set()
    for m in _RX_CNJ.finditer(cabecalho):
        d = digitos(m.group(0))
        if len(d) == DIGITOS_CNJ:
            achados.add(d)
    # A mesma forma preenchida com zeros que a citação vai usar. O cabeçalho
    # também escreve sequencial curto (`RECLAMAÇÃO 76.532`, `RR-1835-06...`),
    # então as duas pontas precisam normalizar igual — normalizar só de um
    # lado é o mesmo que não normalizar.
    for m in _RX_CNJ_FLEX.finditer(cabecalho):
        achados.add(chave_cnj(m.group(0)))
    for m in _RX_CURTO.finditer(cabecalho):
        achados.add(digitos(m.group(0)))
    for m in _RX_CURTO_CRU.finditer(cabecalho):
        d = m.group(0)
        # Ano isolado (1988..2030) não é número de processo.
        if not (len(d) == 4 and 1900 <= int(d) <= 2030):
            achados.add(d)
    return {d for d in achados if d and len(d) >= 4}


class IndiceCanonico:
    """Índice em memória da base congelada de 1.016 registros."""

    def __init__(self, caminho_db: str | Path):
        self.caminho = Path(caminho_db)
        self.registros: dict[str, Registro] = {}
        self.por_numero: dict[str, list[Registro]] = defaultdict(list)
        self.por_numero_proprio: dict[str, list[Registro]] = defaultdict(list)
        self.normativos: list[Registro] = []

    def construir(self) -> "IndiceCanonico":
        if not self.caminho.is_file():
            raise FileNotFoundError(f"base não encontrada: {self.caminho}")
        con = sqlite3.connect(str(self.caminho))
        con.row_factory = sqlite3.Row
        normativos_brutos = []
        for l in con.execute(
            "select documento_id, id, tribunal, ano, relator, natureza, tipo, texto "
            "from documentos"
        ):
            cab = (l["texto"] or "")[:JANELA_CABECALHO]
            r = Registro(
                documento_id=l["documento_id"], id_canonico=int(l["id"]),
                tribunal=l["tribunal"], ano=l["ano"], relator=l["relator"],
                natureza=l["natureza"], tipo=l["tipo"], cabecalho=cab,
            )
            if r.natureza == "acordao":
                # Fora do TST (que tem extração própria abaixo), só o que vem
                # ANTES do corpo identifica os autos. Sem marcador de corpo, ou
                # sem número antes dele, volta à janela fixa — perder o vínculo
                # custa mais que um candidato a mais.
                proprio = cabecalho_proprio(cab) if r.tribunal != "TST" else None
                r.numeros = _numeros_do_cabecalho(proprio) if proprio else set()
                if not r.numeros:
                    r.numeros = _numeros_do_cabecalho(cab)
                if r.tribunal == "TST":
                    r.numero_proprio = numero_proprio_tst(l["texto"] or "")
                    if r.numero_proprio:
                        r.numeros.add(r.numero_proprio)
                        self.por_numero_proprio[r.numero_proprio].append(r)
                r.uf = (_uf_do_cabecalho(proprio) if proprio else None) or _uf_do_cabecalho(cab)
                try:
                    from classes import cadeia, classe_antes_do_numero
                except ImportError:
                    from .classes import cadeia, classe_antes_do_numero
                autos = autos_tst(l["texto"] or "") if r.tribunal == "TST" else None
                r.cadeia = cadeia(classe_antes_do_numero(autos or proprio or cab))
                r.principal = r.numero_proprio or numero_principal(proprio or cab)[0]
                for d in r.numeros:
                    self.por_numero[d].append(r)
            else:
                # Súmulas e dispositivos são o ALVO da resolução, não texto que
                # cita. São 18: cabem em memória e casam por texto normalizado.
                self.normativos.append(r)
                normativos_brutos.append((r.id_canonico, r.natureza, r.tribunal, l["texto"] or ""))
            self.registros[r.documento_id] = r
        con.close()
        # Súmulas e dispositivos da base RECEBIDA (não os do db de desenvolvimento).
        try:
            import normativos
        except ImportError:
            from . import normativos
        self.relatorio_normativos = normativos.carregar_da_base(normativos_brutos)
        return self

    # -- consulta ----------------------------------------------------------

    def candidatos(self, numero_digitos: str, *, tribunal: str | None = None,
                   uf: str | None = None, tribunal_estrito: bool = False) -> list[Registro]:
        """Registros indexados por numero, priorizando autos proprios do TST.

        `tribunal_estrito`: o tribunal está escrito NA PRÓPRIA citação. Aí um
        número que só existe em outro tribunal é contradição, não candidato
        (`HC 123.456 do STF` com o número só no STJ não pode virar `real`). Com o
        tribunal visto só no contexto, que pode ser outra menção, o filtro
        continua brando."""
        saida = list(self.por_numero.get(numero_digitos, ()))
        # Um número dos autos próprios é evidência mais forte que um número
        # incidental da ementa. Mantemos todos os registros que julgam os
        # mesmos autos para o desempate posterior.
        proprios = self.por_numero_proprio.get(numero_digitos, ())
        if proprios and tribunal in (None, "TST"):
            saida = list(proprios)
        if tribunal:
            filtrado = [r for r in saida if r.tribunal == tribunal]
            saida = filtrado if (filtrado or tribunal_estrito) else saida
        if uf:
            estreito = [r for r in saida if r.uf == uf]
            if estreito:
                saida = estreito
        # Um mesmo processo pode ter mais de uma peça na base; o que importa
        # para a cardinalidade é o id canônico distinto.
        vistos, unicos = set(), []
        for r in saida:
            if r.id_canonico in vistos:
                continue
            vistos.add(r.id_canonico)
            unicos.append(r)
        return unicos

    def diagnostico(self) -> dict:
        acordaos = [r for r in self.registros.values() if r.natureza == "acordao"]
        com_num = [r for r in acordaos if r.numeros]
        com_uf = [r for r in acordaos if r.uf]
        por_tribunal = defaultdict(lambda: [0, 0])
        for r in acordaos:
            por_tribunal[r.tribunal][0] += 1
            if r.numeros:
                por_tribunal[r.tribunal][1] += 1
        ambiguos = {d: len({x.id_canonico for x in rs})
                    for d, rs in self.por_numero.items()
                    if len({x.id_canonico for x in rs}) > 1}
        return {
            "registros": len(self.registros),
            "acordaos": len(acordaos),
            "acordaos_com_numero": len(com_num),
            "cobertura_numero": round(100 * len(com_num) / max(len(acordaos), 1), 1),
            "acordaos_com_uf": len(com_uf),
            "normativos": len(self.normativos),
            "chaves_de_numero": len(self.por_numero),
            "chaves_ambiguas": len(ambiguos),
            "tst_com_numero_proprio": sum(
                r.numero_proprio is not None for r in acordaos if r.tribunal == "TST"),
            "por_tribunal": {k: {"total": v[0], "com_numero": v[1]}
                             for k, v in sorted(por_tribunal.items())},
        }


if __name__ == "__main__":
    import json
    import sys
    caminho = sys.argv[1] if len(sys.argv) > 1 else "desafio1_bracis.db"
    idx = IndiceCanonico(caminho).construir()
    print(json.dumps(idx.diagnostico(), ensure_ascii=False, indent=2))
