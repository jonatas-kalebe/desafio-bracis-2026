"""Piloto sintetico com rotulos derivados dos autos proprios da base canonica.

Nao le textos nem gabarito BRACIS. Os registros de origem sao divididos antes
de gerar variantes, para impedir que irmaos atravessem treino/dev/auditoria.

Uso: python bracis/piloto_organico_tst.py --saida bracis/piloto_organico_tst
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

SOLUCAO = Path(__file__).resolve().parent / "solucao"
sys.path.insert(0, str(SOLUCAO))
from indice_cabecalho import (  # noqa: E402
    IndiceCanonico, _RX_TST_AUTOS, _RX_TST_VISTOS, chaves_de_numero,
)

from caminhos import banco  # noqa: E402

#: Base vigente (v2). O piloto_organico_tst/ commitado foi gerado da base v1
#: (dados_bracis/oficial_v1) em 22/09/2026 — ver dados_bracis/PROVENIENCIA.md.
BASE = banco()
SEMENTE = 20260922
CONTEXTOS = (
    "Na fundamentação, o colegiado examinou a jurisprudência pertinente. ",
    "Ao analisar a controvérsia, o relator comparou julgados anteriores. ",
    "Para delimitar a questão processual, a turma consultou decisões do tribunal. ",
    "O recurso exige confronto com a orientação aplicável ao caso. ",
)


def _sha(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _formatar_numero(chave: str) -> str:
    return f"{int(chave[:7])}-{chave[7:9]}.{chave[9:13]}.{chave[13]}.{chave[14:16]}.{chave[16:]}"


def _mutar_sem_alvo(chave: str, indice: IndiceCanonico, rng: random.Random) -> str:
    for _ in range(100):
        pos = rng.randrange(0, 9)
        novo = chave[:pos] + str((int(chave[pos]) + rng.randint(1, 9)) % 10) + chave[pos + 1:]
        if novo not in indice.por_numero:
            return novo
    raise RuntimeError("nao foi possivel criar numero ausente da base")


def _variante(citacao: str, variante: int) -> str:
    if variante == 0:
        return citacao
    if variante == 1:
        return citacao.replace(".5.", ".5.\n")
    if variante == 2:
        return citacao.replace(".", ". ").replace("-", " - ")
    if variante == 3:
        return citacao.replace(".5.", ".5.\n").replace("TST-", "TST - ")
    if variante == 4:
        return citacao.replace("TST-", "TST-\n", 1).replace(".5.", ".5.\n")
    if variante == 5:
        classe, sep, numero = citacao.rpartition("-")
        troca = "0" if "0" in numero else "1"
        return classe + sep + numero.replace(troca, "O" if troca == "0" else "l", 1)
    if variante == 6:
        return citacao.replace("TST-", "TST -\n", 1).replace(".5.", ".5.\n")
    if variante == 7:
        return citacao.replace("TST-", "TST - ", 1).replace(".", ".\n", 2)
    raise ValueError(variante)


def _fonte_tst(indice: IndiceCanonico) -> list[dict]:
    por_id = {r.id_canonico: r for r in indice.registros.values()
              if r.tribunal == "TST" and r.numero_proprio}
    saida = []
    con = sqlite3.connect(BASE)
    for cid, texto in con.execute("SELECT id, texto FROM documentos WHERE tribunal='TST' AND natureza='acordao'"):
        r = por_id.get(cid)
        if r is None:
            continue
        # Uma citacao contendo apenas classe e CNJ nao distingue dois
        # acordaos sobre os mesmos autos. Nao criar um rotulo impossivel.
        if len(indice.por_numero_proprio[r.numero_proprio]) != 1:
            continue
        abertura = _RX_TST_VISTOS.search(texto[:15000])
        proprio = _RX_TST_AUTOS.search(texto, abertura.end(), abertura.end() + 1000) if abertura else None
        if proprio is None or r.numero_proprio not in chaves_de_numero(proprio.group()):
            continue
        saida.append({"id": cid, "documento_origem": r.documento_id,
                      "numero": r.numero_proprio, "classe_numero": proprio.group()})
    con.close()
    return sorted(saida, key=lambda x: x["documento_origem"])


def _documento(fonte: dict, variante: int, indice: IndiceCanonico,
               rng: random.Random) -> dict:
    real = _variante(fonte["classe_numero"], variante)
    falso_numero = _mutar_sem_alvo(fonte["numero"], indice, rng)
    falso = _variante("TST-AIRR-" + _formatar_numero(falso_numero), variante)
    incompleta = (
        "julgado do TST proferido em " + fonte["numero"][9:13] +
        " pela relatoria de um Ministro do Tribunal"
    )
    cabecalho = "Processo nº " + _formatar_numero(fonte["numero"]) + "\n"
    cabecalho += "Identificação dos autos. Dados administrativos do julgamento.\n\n"
    texto = cabecalho + (CONTEXTOS[variante % len(CONTEXTOS)] * 14) + "\n"
    citacoes = []
    for classe, trecho, cid in (("real", real, fonte["id"]),
                                ("inventada", falso, None),
                                ("incompleta", incompleta, None)):
        texto += CONTEXTOS[(variante + len(citacoes)) % len(CONTEXTOS)]
        inicio = len(texto)
        texto += trecho
        citacoes.append({"inicio": inicio, "fim": len(texto), "trecho": trecho,
                         "tipo": "jurisprudencia", "classificacao": classe,
                         "id_canonico": cid})
        texto += ". Prossegue a análise sem outra referência identificada.\n"
    texto += "A inscrição na OAB e os valores monetários não são precedentes.\n"
    assert all(texto[c["inicio"]:c["fim"]] == c["trecho"] for c in citacoes)
    return {"documento_id": f"pilot_{fonte['documento_origem']}_{variante}",
            "origem": fonte["documento_origem"], "variante": variante,
            "nivel": 1 if variante % 4 == 0 else 2, "texto": texto,
            "citacoes": citacoes, "rotulo": "sintetico_verificado_por_base"}


def gerar(saida: Path) -> dict:
    indice = IndiceCanonico(BASE).construir()
    fontes = _fonte_tst(indice)
    rng = random.Random(SEMENTE)
    rng.shuffle(fontes)
    n = len(fontes)
    cortes = (int(n * .65), int(n * .85))
    partes = {"treino": fontes[:cortes[0]], "dev": fontes[cortes[0]:cortes[1]],
              "auditoria": fontes[cortes[1]:]}
    saida.mkdir(parents=True, exist_ok=True)
    variantes = {"treino": (0, 1, 2, 3), "dev": (4, 5), "auditoria": (6, 7)}
    manifest = {"semente": SEMENTE, "fonte": "desafio1_bracis.db:autos_proprios_TST",
                "nao_usa": "bracis/txt ou bracis/goldenset.csv",
                "partes": {}, "variantes_por_parte": variantes}
    for nome, grupo in partes.items():
        path = saida / f"{nome}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for fonte in grupo:
                for variante in variantes[nome]:
                    doc = _documento(fonte, variante, indice, rng)
                    fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
        manifest["partes"][nome] = {"registros": len(grupo),
                                     "documentos": len(grupo) * len(variantes[nome]),
                                     "sha256": _sha(path.read_text(encoding="utf-8"))}
    (saida / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(gerar(a.saida), ensure_ascii=False, indent=2))
