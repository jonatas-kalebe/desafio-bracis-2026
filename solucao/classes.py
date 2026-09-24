"""Cadeia de classes CANÔNICA: `ED-REspe`, `EMBARGOS DE DECLARAÇÃO NO RECURSO
ESPECIAL ELEITORAL` e `Emb. Decl. no REspe` viram a mesma sequência
(embargos, declaracao, recurso, especial, eleitoral).

Para que serve: a base tem o MESMO número em decisões diferentes do mesmo
processo (o recurso, os embargos contra ele, o agravo nos embargos...). O número
não decide qual é; a classe escrita na citação decide. Comparar sacos de
palavras falha entre sigla e extenso: `AgInt no REsp 1.597.443` tem "resp", que
só aparece no cabeçalho ERRADO (`…EMBARGOS DE DIVERGÊNCIA EM RESP`), enquanto o
certo escreve `RECURSO ESPECIAL`. Aqui os dois lados passam pela mesma expansão,
nomes de tribunal e datas saem, e a comparação é da SEQUÊNCIA.
"""
from __future__ import annotations

import re
import unicodedata

#: Vocabulário de classe (sem acento, minúsculo). Tudo fora dele é ignorado:
#: conectivos, "acórdão", "turma", "extrato de ata"...
VOCAB = frozenset("""
agravo regimental interno embargos declaracao divergencia infringentes nulidade recurso
especial extraordinario eleitoral ordinario revista instrumento reclamacao habeas corpus
mandado seguranca apelacao criminal acao direta inconstitucionalidade rescisoria cautelar
penal peticao inquerito conflito competencia suspensao liminar sentenca tutela antecipada
representacao correicao parcial prestacao contas expedicao diploma questao ordem revisao
sentido estrito arguicao descumprimento preceito fundamental investigacao judicial consulta
declaratoria constitucionalidade omissao injuncao trabalhista indignidade incompatibilidade
lista triplice
""".split())

#: Sigla (sem ponto, minúscula) -> extenso. Só siglas SEM ambiguidade entre os
#: cinco tribunais da base (`AP` é ação penal no STF e apelação no STM: fica fora).
SIGLAS = {
    "agrg": "agravo regimental", "agr": "agravo regimental", "agreg": "agravo regimental",
    "agint": "agravo interno", "agin": "agravo interno",
    "edcl": "embargos declaracao", "ed": "embargos declaracao", "embdecl": "embargos declaracao",
    "eresp": "embargos divergencia recurso especial", "ediv": "embargos divergencia",
    "edv": "embargos divergencia",
    "earesp": "embargos divergencia agravo recurso especial",
    "resp": "recurso especial", "recesp": "recurso especial", "aresp": "agravo recurso especial",
    "respe": "recurso especial eleitoral", "respel": "recurso especial eleitoral",
    "arespe": "agravo recurso especial eleitoral", "arespel": "agravo recurso especial eleitoral",
    "re": "recurso extraordinario", "rext": "recurso extraordinario",
    "are": "agravo recurso extraordinario", "rcl": "reclamacao", "recl": "reclamacao",
    "hc": "habeas corpus", "rhc": "recurso habeas corpus", "ms": "mandado seguranca",
    "rms": "recurso mandado seguranca", "rr": "recurso revista",
    "airr": "agravo instrumento recurso revista", "rrag": "recurso revista agravo",
    "ai": "agravo instrumento", "ag": "agravo", "ro": "recurso ordinario",
    "rot": "recurso ordinario trabalhista", "apl": "apelacao", "cc": "conflito competencia",
    "ar": "acao rescisoria", "ac": "acao cautelar", "adi": "acao direta inconstitucionalidade",
    "adpf": "arguicao descumprimento preceito fundamental", "rvc": "revisao criminal",
    "inq": "inquerito", "pet": "peticao", "qo": "questao ordem", "sl": "suspensao liminar",
    "sls": "suspensao liminar sentenca", "ss": "suspensao seguranca",
    "sta": "suspensao tutela antecipada", "rse": "recurso sentido estrito",
    "ein": "embargos infringentes nulidade", "ei": "embargos infringentes",
    "cp": "correicao parcial", "pc": "prestacao contas", "rced": "recurso expedicao diploma",
    "rep": "representacao", "aije": "acao investigacao judicial eleitoral",
    "agarr": "agravo agravo recurso revista", "arr": "agravo recurso revista",
}
_TRIBUNAIS = re.compile(
    r"supremo tribunal federal|superior tribunal de justica|tribunal superior do trabalho"
    r"|tribunal superior eleitoral|superior tribunal militar|\b(?:stf|stj|tst|tse|stm)\b"
    # republicação na RSTJ: `Revista Eletrônica de Jurisprudência` não é classe
    r"|revista eletronica(?: de jurisprudencia)?")
_DATA = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")


def _plano(t: str) -> str:
    t = unicodedata.normalize("NFD", t or "")
    return "".join(c for c in t if unicodedata.category(c) != "Mn").lower()


def cadeia(texto: str) -> tuple[str, ...]:
    """Sequência canônica de palavras de classe do texto (sigla expandida)."""
    t = _DATA.sub(" ", _plano(texto))
    t = _TRIBUNAIS.sub(" ", t)
    # `Ag.Reg.`/`Emb.Decl.`/`Rec.Esp.`: abreviação com ponto vira sigla colada
    t = re.sub(r"\b(ag|emb|rec)\s*\.\s*(reg|decl|esp|int)\b\.?", r"\1\2", t)
    # `E-RR`, `E-ED-RR` (TST): o "e" só é Embargos dentro da cadeia hifenizada —
    # solto é a conjunção (`Embargos Infringentes e de Nulidade`).
    t = re.sub(r"(?:(?<=^)|(?<=[\s\-]))e\s*[-–]\s*(?=[a-z])", " embargos ", t)
    saida: list[str] = []
    for tok in re.findall(r"[a-z]+", t.replace(".", "")):
        if tok not in VOCAB and tok not in SIGLAS:
            # palavra colada ao conectivo na extração do cabeçalho (`nosEMBARGOS`)
            m = re.fullmatch(r"(?:nos|nas|no|na|em|de|do|da)([a-z]{4,})", tok)
            if m and m.group(1) in VOCAB:
                tok = m.group(1)
        if tok in VOCAB:
            saida.append(tok)
        elif tok in SIGLAS:
            saida.extend(SIGLAS[tok].split())
    return tuple(saida)


def classe_antes_do_numero(cabecalho: str) -> str:
    """O trecho do cabeçalho ANTES do número dos autos (datas removidas)."""
    t = _DATA.sub(" ", cabecalho or "")
    # Formato PJe do TSE: `Número: 0602961-74… Classe: AGRAVO DE INSTRUMENTO Órgão…`
    m = re.search(r"Classe:\s*(.{3,80}?)\s*(?:[ÓO]rg[ãa]o|Relator|$)", t)
    if m:
        return m.group(1)
    m = re.search(r"\d(?:[\d.\-/ ]*\d){3,}", t)       # 1º número com 4+ dígitos
    return t[:m.start()] if m else t


def semelhanca(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """1,0 quando as cadeias são IGUAIS; senão 2·LCS/(|a|+|b|)."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return 2 * prev[-1] / (len(a) + len(b)) * 0.99     # nunca empata com a igualdade
