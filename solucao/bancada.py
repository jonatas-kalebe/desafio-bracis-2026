"""Bancada sintética: mede o pipeline com casos gerados DA BASE, não do gabarito.

    python -m solucao.bancada
    python -m solucao.bancada --db outra.db --sorteios 3000

POR QUE ISTO EXISTE
-------------------
Depois das mudanças de 15/09/2026 a metade AJUSTE do goldenset fecha em
**1,0978 com zero erro** — nenhuma citação classificada errado, nenhum id
trocado, nenhuma fronteira fora do lugar. Uma régua que não erra mais não
escolhe entre duas versões boas: continuar ajustando contra ela mede
memorização, não robustez.

A base, ao contrário, tem 996 acórdãos e 18 registros normativos que o
conjunto cego usa igual. Dá para gerar em cima dela muito mais caso do que o
goldenset traz, e cobrar o que se sabe ser verdade por construção.

AS QUATRO SUÍTES
----------------
``ida e volta``   citar cada acórdão pelo número que ele mesmo publica; a
                  resposta certa é `real` com o id daquele acórdão. Mede o
                  índice e a detecção ao mesmo tempo.
``inventada``     o mesmo número com dois dígitos trocados, conferido como
                  ausente da base. A resposta certa é `inventada`, e qualquer
                  `real` aqui é alucinação carimbada como verificada — o erro
                  que a métrica pune em dobro (τ). **Invariante: zero.**
``sorteada``      número aleatório no formato de cada classe. Mede colisão:
                  quantas viram `real` por acaso.
``distrator``     CEP, OAB, valor em reais, `fls. 234/567`, data, número dos
                  próprios autos. Nenhum deles é citação. **Invariante: zero.**

Os dois invariantes fazem o comando sair com código 1. As outras duas suítes
são placar: em 15/09/2026, ida e volta deu 905 ids certos de 996 e a sorteada,
nenhum `real` em 3.200 sorteios.

Os 4 casos que a ida e volta ainda dá como `inventada` são limitação DESTA
bancada, não do pipeline: o cabeçalho deles traz o número quebrado pelo OCR do
próprio acervo (`Nº 1-19. 201 7.6.18.0021`), e `_numero_escrito` monta a
citação com o pedaço errado. Citados com o número bem escrito, os quatro
resolvem `real` no id certo.

POR QUE A BANCADA REESCREVE O NÚMERO EM VEZ DE PEDIR AO ÍNDICE
--------------------------------------------------------------
`_numero_escrito` repete, de propósito, a leitura do cabeçalho que
`indice_cabecalho` faz. Uma bancada que monta o caso com a mesma função que
está testando só confirma a si mesma: se a leitura do cabeçalho quebrar, as
duas pontas quebram juntas e a suíte continua verde.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from classificar import classificar  # noqa: E402
from extrair import extrair  # noqa: E402
from indice_cabecalho import (IndiceCanonico, bloco_de_identificacao,  # noqa: E402
                              chave_cnj, digitos)

RAIZ = AQUI.parent

#: Como cada sigla do índice é escrita numa citação. O índice normaliza em
#: caixa alta para comparar; a citação usa a grafia forense.
ESCRITA_DA_CLASSE = {
    "ARESPE": "AREspe", "RESPE": "REspe", "ARESP": "AREsp", "ERESP": "EREsp",
    "RESP": "REsp", "ARE": "ARE", "RE": "RE", "RHC": "RHC", "HC": "HC",
    "RMS": "RMS", "MS": "MS", "RCL": "Rcl", "AR": "AR", "CC": "CC", "CJ": "CJ",
    "AP": "AP", "PET": "Pet", "SL": "SL", "SS": "SS", "CAUINOM": "Pet",
    "APL": "APL", "RSE": "RSE", "AGINT": "AgInt", "EDCL": "EDcl", "EI": "EI",
    "CP": "CP", "RO": "RO", "AI": "AI", "PC": "PC", "RP": "Rp",
    "TUTCAUT": "TutCautAnt", "AC": "AC", "AIJE": "AIJE", "LT": "LT", "INQ": "Inq",
}

#: Prosa em volta da citação. O extrator olha o contexto anterior (distrator) e
#: a posição (zona de cabeçalho), então a citação precisa vir no corpo.
_PROSA = "Trata-se de parecer sobre a controvérsia dos autos. " * 20

_RX_NUMERO_ESCRITO = re.compile(
    r"\d{1,7}[\-\s]*\d{2}[.\s]*\d{4}[.\s]*\d[.\s]*\d{2}[.\s]*\d{4}"
    r"|\d{1,3}(?:\.\d{3})+|\b\d{4,9}\b")
_RX_ID_TST = re.compile(
    r"(?is)(?:vistos[^.]{0,120}?autos\s+de\s+[^,;]{0,90}?|processo\s+n?[º°o]?\.?\s*)"
    r"TST[\s\-]+(?:[A-Za-z]{1,6}[\s\-]+){1,6}"
    r"(\d{1,7}[\-\s]*\d{2}[.\s]*\d{4}[.\s]*\d[.\s]*\d{2}[.\s]*\d{4})")

DISTRATORES = [
    "O escritório fica na Rua das Flores, 120, Macapá - AP 68900-000, conforme os autos.",
    "Advogado: Leonardo Maestri - OAB: 54325/SC e outros interessados no feito.",
    "Conforme a nota fiscal nº 33.128 emitida em 2020 pela empresa contratada.",
    "O valor da causa foi fixado em R$ 1.234.567,89 na inicial, conforme fls. 234/567.",
    "A CC (Código Civil) e o CPC tratam do tema em capítulos distintos.",
    "Publicado no DJe de 12.03.2021, com trânsito em julgado em 2.4.2021.",
    "Autos nº 0003152-05.2005.4.03.6100, protocolo 2021.0001234-5 no sistema.",
    "Processo nº 8133385-26.2020.5.05.4913, distribuído por sorteio em 2020.",
]


def _numero_escrito(texto: str, tribunal: str | None) -> str | None:
    """O número do processo como ele **está escrito** no documento."""
    if tribunal == "TST":
        m = _RX_ID_TST.search(texto)
        return re.sub(r"\s+", "", m.group(1)) if m else None
    bloco = bloco_de_identificacao(texto)
    for m in _RX_NUMERO_ESCRITO.finditer(bloco):
        d = digitos(m.group(0))
        if len(d) < 3 or (len(d) == 4 and 1900 <= int(d) <= 2030):
            continue
        if re.search(r"(?i)(pagina|de)\s*$", bloco[:m.start()]):
            continue
        return m.group(0).strip()
    return None


def _citacao(registro, numero: str) -> str:
    sigla = ESCRITA_DA_CLASSE.get(registro.classe or "", "")
    if registro.tribunal == "TST":
        sigla = "RR"
    uf = f"/{registro.uf}" if registro.uf else ""
    prefixo = f"{sigla} nº " if sigla else ""
    return f"{prefixo}{numero}{uf}"


def _julgar(citacao: str, indice):
    """Roda o pipeline inteiro sobre uma frase que contém a citação."""
    frase = f"{_PROSA}Nesse sentido, confira-se {citacao}, aplicável à espécie.\n"
    inicio = frase.index(citacao)
    fim = inicio + len(citacao)
    melhor, melhor_iou = None, 0.0
    for span in extrair(frase):
        comum = min(fim, span.fim) - max(inicio, span.inicio)
        if comum <= 0:
            continue
        iou = comum / ((fim - inicio) + (span.fim - span.inicio) - comum)
        if iou > melhor_iou:
            melhor, melhor_iou = span, iou
    if melhor_iou < 0.5:
        return "nao_detectada", None
    decisao = classificar(melhor, indice, frase)
    return decisao.classificacao, decisao.id_canonico


def ida_e_volta(indice, acordaos) -> dict:
    """Citar cada acórdão pelo próprio número devolve o próprio acórdão?"""
    conta, perdidos = Counter(), []
    for r in acordaos:
        numero = _numero_escrito(getattr(r, "texto_completo", r.cabecalho), r.tribunal)
        if not numero:
            conta["sem numero no cabecalho"] += 1
            continue
        classe, ident = _julgar(_citacao(r, numero), indice)
        if classe == "real" and ident == r.id_canonico:
            conta["id certo"] += 1
        elif classe == "real":
            conta["id de outro registro"] += 1
        else:
            conta[classe] += 1
            if len(perdidos) < 8:
                perdidos.append(f"{r.tribunal} {r.id_canonico}: {_citacao(r, numero)} -> {classe}")
    return {"contagem": dict(conta.most_common()), "exemplos": perdidos}


def inventadas(indice, acordaos, semente: int) -> dict:
    """Número inexistente, no formato certo, tem de sair `inventada`."""
    rnd = random.Random(semente)
    chaves = set(indice.por_numero)
    conta, vazamentos = Counter(), []
    for r in acordaos:
        numero = _numero_escrito(getattr(r, "texto_completo", r.cabecalho), r.tribunal)
        if not numero:
            continue
        posicoes = [i for i, c in enumerate(numero) if c.isdigit()]
        if len(posicoes) < 2:
            continue
        for _ in range(12):
            troca = list(numero)
            for i in rnd.sample(posicoes, 2):
                troca[i] = str((int(numero[i]) + rnd.randint(1, 8)) % 10)
            falso = "".join(troca)
            if digitos(falso) in chaves or (chave_cnj(falso) or "") in chaves:
                continue
            classe, ident = _julgar(_citacao(r, falso), indice)
            conta[classe] += 1
            if classe == "real" and len(vazamentos) < 8:
                vazamentos.append(f"{_citacao(r, falso)} -> id {ident}")
            break
    return {"contagem": dict(conta.most_common()), "viraram_real": vazamentos}


def sorteadas(indice, quantas: int, semente: int) -> dict:
    """Número aleatório: quantos casam com a base por acaso?"""
    rnd = random.Random(semente)
    ufs = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "PE", "CE", "GO", "DF", "RO"]
    conta, exemplos = Counter(), []
    for sigla, digitos_ in (("Rcl", 5), ("RHC", 5), ("REsp", 7), ("APL", 0)):
        for _ in range(quantas):
            if digitos_:
                n = f"{rnd.randrange(10 ** (digitos_ - 1), 10 ** digitos_):,}".replace(",", ".")
            else:
                n = (f"{rnd.randrange(7000000, 7999999)}-{rnd.randrange(10, 99)}"
                     f".{rnd.randrange(2015, 2026)}.7.00.0000")
            classe, ident = _julgar(f"{sigla} nº {n}/{rnd.choice(ufs)}", indice)
            conta[f"{sigla}:{classe}"] += 1
            if classe == "real" and len(exemplos) < 8:
                exemplos.append(f"{sigla} nº {n} -> id {ident}")
    return {"viraram_real": {k.split(":")[0]: v for k, v in conta.items() if k.endswith(":real")},
            "exemplos": exemplos}


def distratores() -> dict:
    """Número que não é citação não pode virar span."""
    sobras = [(t, s.trecho) for t in DISTRATORES for s in extrair(t)]
    return {"textos": len(DISTRATORES), "spans_indevidos": len(sobras),
            "quais": [f"«{trecho}» em «{texto[:48]}…»" for texto, trecho in sobras]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(RAIZ / "desafio1_bracis.db"))
    ap.add_argument("--sorteios", type=int, default=1500,
                    help="citações sorteadas por classe (padrão: 1500)")
    ap.add_argument("--semente", type=int, default=20260915)
    args = ap.parse_args()

    indice = IndiceCanonico(args.db).construir()
    acordaos = [r for r in indice.registros.values() if r.natureza == "acordao"]
    # `cabecalho` guarda só os primeiros caracteres; o TST precisa do texto
    # inteiro, porque o identificador dele mora depois da ementa.
    import sqlite3
    con = sqlite3.connect(args.db)
    textos = {int(i): t for i, t in con.execute(
        "select id, texto from documentos where natureza='acordao'")}
    con.close()
    for r in acordaos:
        r.texto_completo = textos.get(r.id_canonico, r.cabecalho)

    relatorio = {
        "base": {"acordaos": len(acordaos), "normativos": len(indice.normativos),
                 "chaves": len(indice.por_numero),
                 "chaves_ambiguas": sum(
                     1 for v in indice.por_numero.values()
                     if len({x.id_canonico for x in v}) > 1)},
        "ida_e_volta": ida_e_volta(indice, acordaos),
        "inventadas": inventadas(indice, acordaos, args.semente),
        "sorteadas": sorteadas(indice, args.sorteios, args.semente),
        "distratores": distratores(),
    }
    print(json.dumps(relatorio, ensure_ascii=False, indent=1))

    falhas = []
    if relatorio["inventadas"]["contagem"].get("real"):
        falhas.append("citação inventada saiu como real (τ)")
    if relatorio["distratores"]["spans_indevidos"]:
        falhas.append("distrator virou citação")
    for f in falhas:
        print(f"FALHOU: {f}", file=sys.stderr)
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
