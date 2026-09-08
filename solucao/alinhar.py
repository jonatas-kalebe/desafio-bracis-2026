"""Alinhamento de decodificação — nenhum peso é tocado aqui.

O QUE O DIAGNÓSTICO MOSTROU
---------------------------
O tagger não é cego às citações do BRACIS; ele as **estilhaça**. Um único
número CNJ sai em oito pedaços com rótulo alternado::

    OURO   'RSE nº 7000592-58.2025.7.00.0000/DF'
    PRED   EXTERNAL_CASE '7000'  SOURCE_CASE '592'  EXTERNAL_CASE '-'
           SOURCE_CASE '58'      EXTERNAL_CASE '.'  SOURCE_CASE '2025' ...

Com IoU >= 0,5 cada pedaço é um fracasso, e a citação inteira conta como não
detectada. O buraco não é de detecção: é de **decodificação** e de
**convenção**. Este módulo corrige as duas coisas fora do modelo, o que
significa que nada aqui pode ser confundido com aprendizado — e que o efeito
de cada correção é isolável.

QUATRO PASSOS, LIGÁVEIS UM A UM
-------------------------------
``costurar``  junta pedaços vizinhos quando o que os separa é vazio ou é
              pontuação de número (``.  -  /``). É o conserto do estilhaço.
``origem``    conta ``SOURCE_CASE`` como citação. Não é conserto, é
              **pergunta diferente**: o BRACIS pergunta "isto é uma citação?",
              e nossa ontologia responde "é a citação *do próprio caso*". Para
              mascaramento a distinção é essencial (DEC-0004); para detecção,
              não existe.
``rubrica``   estende à esquerda sobre o nome da peça (``AgRg no AREsp``,
              ``Recurso em Habeas Corpus nº``). O gabarito humano marca a
              citação inteira; nós marcamos o identificador.
``artigo``    o mesmo para lei: nós marcamos ``CPC``, o gabarito marca
              ``art. 373, I, do CPC``.

NENHUM DELES É NEUTRO. ``costurar`` pode colar duas citações vizinhas;
``rubrica`` pode engolir texto que não é citação. Por isso cada um é medido
sozinho, e só na metade AJUSTE da partição.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

#: Só isto pode separar dois pedaços do MESMO número.
_LIGA = re.compile(r"^[\s.\-/º°]{0,3}$")

#: Onde uma rubrica pode começar: palavra maiúscula, sigla, ou conectivo curto.
_PALAVRA_RUBRICA = re.compile(
    r"(?:[A-ZÀ-Ý][\wÀ-ÿ]*|[A-Z]{2,}(?:-[A-Z]+)*|n[.ºo°]{1,2}|"
    r"n[oº]|no|na|em|de|do|da|dos|das|e)$")

#: `art. 373, I, do` / `artigo 5º, § 2º, da` / `arts. 1 e 2 da`
_ARTIGO = re.compile(
    r"(?:\b[Aa]rt(?:igos?|s?)?\.?\s*"
    r"[\d]+[\dºo°.\-]*"
    r"(?:\s*,\s*(?:§\s*[\d]+[ºo°]?|[IVXLCDM]+|[a-z]\)|inciso\s+[IVXLCDM]+|"
    r"alínea\s+[a-z]|caput|parágrafo\s+único))*"
    r"(?:\s*(?:,|e|a)\s*[\d]+[\dºo°.\-]*)*"
    r"(?:\s*,)?\s*(?:d[oae]s?\s+)?)$")

#: Rótulos que carregam identificador de caso e portanto podem ser costurados.
_COSTURAVEIS = frozenset({
    "EXTERNAL_CASE", "EXTERNAL_CASE_ID", "EXTERNAL_CASE_METADATA",
    "EXTERNAL_CASE_TOPIC", "SOURCE_CASE", "OTHER_ID",
})

MAX_SPAN = 160


@dataclass(frozen=True)
class Span:
    """Espelha o span do tagger; só o que a avaliação usa."""
    inicio: int
    fim: int
    rotulo: str
    texto: str


def _para_span(s) -> Span:
    return Span(s.inicio, s.fim, s.rotulo, s.texto)


def _rotulo_dominante(pedacos: list[Span]) -> str:
    """Quem cobre mais caracteres nomeia o span costurado.

    Empate resolve por ordem de aparição — nunca por ordem de `set`, que muda
    entre execuções e faria o resultado depender do hash da string.
    """
    peso: dict[str, int] = {}
    for p in pedacos:
        peso[p.rotulo] = peso.get(p.rotulo, 0) + (p.fim - p.inicio)
    melhor = max(peso.values())
    for p in pedacos:
        if peso[p.rotulo] == melhor:
            return p.rotulo
    return pedacos[0].rotulo


def costurar(spans: list[Span], texto: str) -> list[Span]:
    """Junta pedaços do mesmo identificador."""
    ordenados = sorted(spans, key=lambda s: (s.inicio, s.fim))
    saida: list[Span] = []
    grupo: list[Span] = []

    def fechar() -> None:
        if not grupo:
            return
        a, b = grupo[0].inicio, max(g.fim for g in grupo)
        saida.append(Span(a, b, _rotulo_dominante(grupo), texto[a:b]))
        grupo.clear()

    for s in ordenados:
        if not grupo:
            grupo.append(s)
            continue
        anterior = max(g.fim for g in grupo)
        meio = texto[anterior:s.inicio] if s.inicio > anterior else ""
        junta = (
            s.rotulo in _COSTURAVEIS
            and grupo[-1].rotulo in _COSTURAVEIS
            and s.inicio - grupo[0].inicio < MAX_SPAN
            and bool(_LIGA.match(meio))
        )
        if junta:
            grupo.append(s)
        else:
            fechar()
            grupo.append(s)
    fechar()
    return saida


def _estender_esquerda(texto: str, inicio: int, padrao: re.Pattern,
                       limite: int) -> int:
    """Recua ate o inicio do *casamento*, nao ate o inicio da janela.

    `search` sobre uma janela larga acha o padrao ancorado em `$` e devolve
    True para qualquer janela que o contenha -- pegar a borda da janela
    engoliria `"nos termos do "` junto com `"art. 818 da "`. O que interessa
    e `m.start()`.
    """
    piso = max(0, inicio - limite)
    m = padrao.search(texto[piso:inicio])
    if not m:
        return inicio
    a = piso + m.start()
    return a if a == 0 or not texto[a - 1].isalnum() else inicio


def rubrica(spans: list[Span], texto: str) -> list[Span]:
    """`1.708.000/SP` -> `Agravo em Recurso Especial nº 1.708.000/SP`."""
    saida = []
    for s in spans:
        if s.rotulo not in _COSTURAVEIS:
            saida.append(s)
            continue
        a = s.inicio
        # Anda para trás palavra a palavra enquanto a palavra parecer rubrica.
        while a > s.inicio - 70:
            m = re.search(r"([\wÀ-ÿ.º°]+)[\s]*$", texto[max(0, a - 30):a])
            if not m:
                break
            novo = max(0, a - 30) + m.start(1)
            if not _PALAVRA_RUBRICA.match(m.group(1)):
                break
            if "\n\n" in texto[novo:a]:
                break
            a = novo
        saida.append(replace(s, inicio=a, texto=texto[a:s.fim]) if a < s.inicio
                     else s)
    return saida


def artigo(spans: list[Span], texto: str) -> list[Span]:
    """`CPC` -> `art. 373, I, do CPC`."""
    saida = []
    for s in spans:
        if s.rotulo not in ("LAW", "LAW_REFERENCE"):
            saida.append(s)
            continue
        a = _estender_esquerda(texto, s.inicio, _ARTIGO, 80)
        saida.append(replace(s, inicio=a, texto=texto[a:s.fim]) if a < s.inicio
                     else s)
    return saida


PASSOS = {"costurar": costurar, "rubrica": rubrica, "artigo": artigo}


def aplicar(spans, texto: str, passos: list[str]) -> list[Span]:
    """`origem` não está aqui: é escolha de *aceitação*, não de span."""
    fora = [_para_span(s) for s in spans]
    for nome in passos:
        if nome == "origem":
            continue
        fora = PASSOS[nome](fora, texto)
    return fora
