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
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# `python -m solucao.indice_cabecalho` poe a RAIZ no sys.path, nao
# `solucao/`, e os modulos daqui se importam pelo nome simples — mesma
# solucao que `gerar_submissao` ja usava.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import normativos  # noqa: E402

#: Quanto do começo do documento conta como cabeçalho. Generoso: o TST enterra o
#: número depois de uma ementa inteira, e cortar curto demais o deixaria de fora.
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
#: O espaço dentro do ANO é ruído de OCR do próprio acervo, não do nível 2:
#: a base traz `Nº 1-19. 201 7.6.18.0021` no cabeçalho de acórdãos do TSE.
#: Sem tolerar isso, o número do processo não vira chave e o acórdão fica
#: inalcançável pelo próprio identificador.
_RX_CNJ_FLEX = re.compile(
    r"(\d{1,7})[-\s]*(\d{2})[.\s]*((?:\d\s?){3}\d)[.\s]*(\d)[.\s]*(\d{2})[.\s]*(\d{4})"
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
        if antes.isdigit() or depois.isdigit():
            saida[i] = _LETRA_POR_DIGITO[c]
    return "".join(saida)


def chave_cnj(texto: str) -> str | None:
    """CNJ em 20 dígitos, com a parte sequencial preenchida com zeros."""
    m = _RX_CNJ_FLEX.search(texto or "")
    if not m:
        return None
    seq, dv, ano, jus, trib, org = m.groups()
    return f"{int(seq):07d}{dv}{digitos(ano)}{jus}{trib}{org}"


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
    for v in variantes:
        d = digitos(v)
        if len(d) >= 4:
            chaves.add(d)
    return chaves


#: Onde termina o bloco que IDENTIFICA o processo e começa o resto do
#: documento. Depois do relator vêm as partes, os advogados (com número de
#: OAB) e a ementa, que cita outros processos no mesmo formato — era daí que
#: vinha o ruído do índice: 4,8 números por acórdão e 524 chaves batendo com
#: mais de um registro. Medido: indexar só este bloco leva a ida e volta pela
#: base de 744 para 837 ids certos e derruba de 100 para 4 os acórdãos que a
#: própria base deixava de achar pelo número que eles mesmos publicam.
_RX_FIM_DA_IDENTIFICACAO = re.compile(
    r"\b(RELATORA?|REDATORA?|REVISORA?|EMENTA|AGRAVANTE|AGTE|RECORRENTE|RECTE"
    r"|IMPETRANTE|IMPTE|REQUERENTE|REQTE|RECLAMANTE|RECLTE|EMBARGANTE|EMBTE"
    r"|APELANTE|APTE|PACIENTE|ADVOGAD\w*|OAB|INTERESSAD\w*|SUSCITANTE|ORIGEM"
    r"|PROCED\w*|VISTOS)\b")

#: O TST não põe o número no alto. Ele aparece na frase que abre o voto —
#: `Vistos, relatados e discutidos estes autos de Recurso de Revista nº
#: TST-RR-…` — depois de uma ementa inteira: em 133 dos 198 acórdãos isso cai
#: além do caractere 2.400, fora da janela. Resultado medido: só 65 dos 198
#: eram alcançáveis pelo próprio número, e toda citação a eles saía
#: `inventada`. Ancorar na frase acha 196 dos 198 e leva a ida e volta no TST
#: de 137 para 187 acertos. Pegar "o CNJ mais frequente do texto" NÃO serve:
#: escolhe o processo errado em 78 dos 198, porque o acórdão cita precedentes
#: exatamente no mesmo formato.
_RX_ID_TST = re.compile(
    r"(?is)(?:vistos[^.]{0,120}?autos\s+de\s+[^,;]{0,90}?"
    r"|processo\s+n?[º°o]?\.?\s*)"
    r"TST[\s\-]+(?:[A-Za-z]{1,6}[\s\-]+){1,6}"
    r"(\d{1,7}[\-\s]*\d{2}[.\s]*\d{4}[.\s]*\d[.\s]*\d{2}[.\s]*\d{4})")

#: Como o CABEÇALHO escreve a classe do processo -> a sigla com que a citação
#: a chama. Inventário dos 996 acórdãos da base. A ordem vai do mais
#: específico para o mais genérico, e é ela que faz valer a classe de dentro:
#: `EDcl no AgInt no AGRAVO EM RECURSO ESPECIAL` é um AREsp, não um EDcl.
SIGLA_DA_CLASSE: list[tuple[str, str]] = [
    ("AGRAVO EM RECURSO ESPECIAL ELEITORAL", "ARESPE"),
    ("RECURSO ESPECIAL ELEITORAL", "RESPE"),
    ("AGRAVO EM RECURSO ESPECIAL", "ARESP"),
    ("EMBARGOS DE DIVERGENCIA", "ERESP"),
    ("RECURSO ESPECIAL", "RESP"),
    ("RECURSO EXTRAORDINARIO COM AGRAVO", "ARE"),
    ("RECURSO EXTRAORDINARIO", "RE"),
    ("RECURSO ORDINARIO EM HABEAS CORPUS", "RHC"),
    ("RECURSO EM HABEAS CORPUS", "RHC"),
    ("HABEAS CORPUS", "HC"),
    ("RECURSO ORD. EM MANDADO DE SEGURANCA", "RMS"),
    ("RECURSO EM MANDADO DE SEGURANCA", "RMS"),
    ("MANDADO DE SEGURANCA", "MS"),
    ("RECLAMACAO", "RCL"),
    ("ACAO RESCISORIA", "AR"),
    ("CONFLITO DE COMPETENCIA", "CC"),
    ("CONFLITO DE JURISDICAO", "CJ"),
    ("ACAO PENAL", "AP"),
    ("PETICAO", "PET"),
    ("SUSPENSAO DE LIMINAR", "SL"),
    ("SUSPENSAO DE SEGURANCA", "SS"),
    ("CAUTELAR INOMINADA", "CAUINOM"),
    ("APELACAO", "APL"),
    ("RECURSO EM SENTIDO ESTRITO", "RSE"),
    ("AGRAVO INTERNO", "AGINT"),
    ("EMBARGOS DE DECLARACAO", "EDCL"),
    ("EMBARGOS INFRINGENTES", "EI"),
    ("CORREICAO PARCIAL", "CP"),
    ("RECURSO ORDINARIO", "RO"),
    ("AGRAVO DE INSTRUMENTO", "AI"),
    ("PRESTACAO DE CONTAS", "PC"),
    ("REPRESENTACAO", "RP"),
    ("TUTELA CAUTELAR ANTECEDENTE", "TUTCAUT"),
    ("ACAO CAUTELAR", "AC"),
    ("ACAO DE INVESTIGACAO JUDICIAL ELEITORAL", "AIJE"),
    ("LISTA TRIPLICE", "LT"),
    ("INQUERITO", "INQ"),
]

#: A mesma classe, agora do lado da CITAÇÃO: sigla ou nome por extenso. Tem
#: dois usos em `classificar`: desempatar quando o número casa com mais de um
#: registro e RECUSAR quando o número existe na base mas pertence a processo
#: de outra classe. Medido no segundo uso: 2.000 citações de `RHC` com número
#: sorteado produziam 10 `real` por colisão; com a recusa, nenhuma.
_CLASSE_CITADA: list[tuple[str, str]] = [
    (r"\bARESPE\b|AGRAVO EM RECURSO ESPECIAL ELEITORAL", "ARESPE"),
    (r"\bRESPE\b|RECURSO ESPECIAL ELEITORAL", "RESPE"),
    (r"\bARESP\b|\bA\.?RESP\b|AGRAVO EM RECURSO ESPECIAL", "ARESP"),
    (r"\bERESP\b|\bEDV\b|EMBARGOS DE DIVERGENCIA", "ERESP"),
    (r"\bRESP\b|\bR\.?\s?ESP\b|\bREC\.?\s?ESP\b|RECURSO ESPECIAL", "RESP"),
    (r"\bARE\b|RECURSO EXTRAORDINARIO COM AGRAVO", "ARE"),
    (r"\bRE\b|\bREXT\b|RECURSO EXTRAORDINARIO", "RE"),
    (r"\bRHC\b|RECURSO (?:ORDINARIO )?EM HABEAS CORPUS", "RHC"),
    (r"\bHC\b|\bH\.\s?C\.|HABEAS CORPUS", "HC"),
    (r"\bRMS\b|RECURSO (?:ORDINARIO )?EM MANDADO DE SEGURANCA", "RMS"),
    (r"\bMS\b|MANDADO DE SEGURANCA", "MS"),
    (r"\bRCL\b|\bRECL\b|RECLAMACAO", "RCL"),
    (r"\bAR\b|ACAO RESCISORIA", "AR"),
    (r"\bCC\b|CONFLITO DE COMPETENCIA", "CC"),
    (r"\bCJ\b|CONFLITO DE JURISDICAO", "CJ"),
    (r"\bAP\b|ACAO PENAL", "AP"),
    (r"\bPET\b|PETICAO", "PET"),
    (r"\bSLS?\b|SUSPENSAO DE LIMINAR", "SL"),
    (r"\bSS\b|SUSPENSAO DE SEGURANCA", "SS"),
    (r"\bAPL\b|APELACAO", "APL"),
    (r"\bRSE\b|RECURSO EM SENTIDO ESTRITO", "RSE"),
    (r"\bAGINT\b|\bAG\.?\s?INT\b|AGRAVO INTERNO", "AGINT"),
    (r"\bEDCL\b|\bEDS?\b|EMBARGOS DE DECLARACAO|EMB\.?\s?DECL", "EDCL"),
    (r"\bEI\b|EMBARGOS INFRINGENTES", "EI"),
    (r"\bCP\b|CORREICAO PARCIAL", "CP"),
    (r"\bROE?\b|RECURSO ORDINARIO", "RO"),
    (r"\bAI\b|AGRAVO DE INSTRUMENTO", "AI"),
    (r"\bPC\b|PRESTACAO DE CONTAS", "PC"),
    (r"\bR-?RP\b|REPRESENTACAO", "RP"),
    (r"\bAC\b|ACAO CAUTELAR", "AC"),
    (r"\bAIJE\b", "AIJE"),
    (r"\bINQ\b|INQUERITO", "INQ"),
]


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
    uf: str | None = None
    cabecalho: str = ""
    #: Classe processual do PRÓPRIO processo, na sigla de
    #: `SIGLA_DA_CLASSE`. `None` quando o cabeçalho não a nomeia — e aí
    #: ela não desempata nada, em vez de desempatar errado.
    classe: str | None = None


def _uf_do_cabecalho(cabecalho: str) -> str | None:
    """UF do cabeçalho, aceitando sigla (``- PR``, ``/DF``) e nome por extenso."""
    plano = sem_acento(cabecalho).upper()
    m = re.search(r"[-/]\s*([A-Z]{2})\b", plano)
    if m and m.group(1) in UFS:
        return m.group(1)
    # STF: nome do estado por extenso, logo após o número.
    for nome, sigla in sorted(UF_POR_EXTENSO.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(nome)}\b", plano):
            return sigla
    return None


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


def bloco_de_identificacao(texto: str) -> str:
    """Do começo do documento até o primeiro rótulo de relator, parte ou ementa.

    É o pedaço em que o acórdão diz qual processo ele é. O que vem depois —
    advogados com OAB, ementa, voto — traz números de OUTROS processos, e era
    isso que enchia o índice de chave que não identifica ninguém.
    """
    plano = sem_acento(texto[:1500]).upper()
    m = _RX_FIM_DA_IDENTIFICACAO.search(plano)
    return texto[:m.start()] if m else texto[:400]


def _classe_do_cabecalho(bloco: str) -> str | None:
    plano = sem_acento(bloco).upper()
    for frase, sigla in SIGLA_DA_CLASSE:
        if frase in plano:
            return sigla
    return None


def classe_citada(trecho: str) -> str | None:
    """A classe processual que a CITAÇÃO nomeia, na sigla do índice.

    Duas guardas, e as duas custaram caro antes de existir:

    * a UF do fim do trecho sai antes do casamento. `/MS` é Mato Grosso do
      Sul, e lê-lo como Mandado de Segurança fazia a recusa por classe
      rejeitar `Rcl 66.679/MS` — a citação do próprio acórdão. Medido: 3 dos
      996 acórdãos viravam `inventada` ao serem citados por si mesmos. `AC`,
      `AP` e `RO` são as outras siglas que também são UF;
    * a classe só vale se vier um NÚMERO depois dela. É a ordem da citação
      (`REsp 1.234.567`), e é o que separa a sigla do nome de parte ou de
      palavra solta no meio da frase.
    """
    plano = sem_acento(trecho).upper()
    plano = re.sub(r"[-/(]\s*[A-Z]{2}\s*\)?\s*$", " ", plano).strip()
    for padrao, sigla in _CLASSE_CITADA:
        m = re.search(padrao, plano)
        if m and re.match(r"[\s\-.:]*(?:N[º°O.]*)?\s*\d", plano[m.end():]):
            return sigla
    return None


def numeros_do_processo(texto: str, tribunal: str | None) -> tuple[set[str], str | None]:
    """`(chaves, classe)` do processo que o documento **é** — não dos que ele cita."""
    if tribunal == "TST":
        m = _RX_ID_TST.search(texto)
        chave = chave_cnj(m.group(1)) if m else None
        if chave:
            # A classe do TST fica em branco de propósito: o identificador é
            # sempre CNJ de 20 dígitos, que não colide com nada, então o
            # desempate por classe não teria o que resolver ali — e normalizar
            # `AgARR`, `Ag-ARR` e `ARR` para a mesma sigla só criaria uma
            # oportunidade nova de errar.
            return {chave}, None
    bloco = bloco_de_identificacao(texto)
    return _numeros_do_cabecalho(bloco), _classe_do_cabecalho(bloco)


class IndiceCanonico:
    """Índice em memória da base congelada de 1.016 registros."""

    def __init__(self, caminho_db: str | Path):
        self.caminho = Path(caminho_db)
        self.registros: dict[str, Registro] = {}
        self.por_numero: dict[str, list[Registro]] = defaultdict(list)
        self.normativos: list[Registro] = []

    def construir(self) -> "IndiceCanonico":
        con = sqlite3.connect(str(self.caminho))
        con.row_factory = sqlite3.Row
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
                texto = l["texto"] or ""
                r.numeros, r.classe = numeros_do_processo(texto, r.tribunal)
                r.uf = _uf_do_cabecalho(bloco_de_identificacao(texto))
                for d in r.numeros:
                    self.por_numero[d].append(r)
            else:
                # Súmulas e dispositivos são o ALVO da resolução, não texto que
                # cita. São 18: cabem em memória e casam por texto normalizado.
                self.normativos.append(r)
            self.registros[r.documento_id] = r
        con.close()
        # Desde a versão final do dataset cada súmula e cada dispositivo abre
        # dizendo quem é; quem lê esse título e monta a tabela é `normativos`.
        normativos.indexar(self.normativos)
        return self

    # -- consulta ----------------------------------------------------------

    def candidatos(self, numero_digitos: str, *, tribunal: str | None = None,
                   uf: str | None = None) -> list[Registro]:
        """Registros cujo CABEÇALHO traz este número, filtrados por tribunal/UF."""
        saida = list(self.por_numero.get(numero_digitos, ()))
        if tribunal:
            saida = [r for r in saida if r.tribunal == tribunal] or saida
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
            "por_tribunal": {k: {"total": v[0], "com_numero": v[1]}
                             for k, v in sorted(por_tribunal.items())},
        }


if __name__ == "__main__":
    import json
    import sys
    caminho = sys.argv[1] if len(sys.argv) > 1 else "desafio1_bracis.db"
    idx = IndiceCanonico(caminho).construir()
    print(json.dumps(idx.diagnostico(), ensure_ascii=False, indent=2))
