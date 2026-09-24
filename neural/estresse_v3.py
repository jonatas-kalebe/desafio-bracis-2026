"""ESTRESSE v3: registros verificados da base sob as famílias do `ruido_v3`
(pesquisa de 24/09/2026), mais listas adjacentes e prosa-armadilha.

Cada registro recebe 3 famílias sorteadas do `ruido_v3.FAMILIAS`; a citação vai
limpa para `fabrica.montar` (nível 0), então o ruído é SÓ o da família. Metade
das citações cai em peças de LISTA (`⟦X⟧; ⟦X⟧; ⟦X⟧`), com frases que têm ano,
tribunal e número mas NÃO são citação (`Em 2019, o STJ julgou 412.556 processos`).

Conjunto de DESENVOLVIMENTO (registros dos cegos gastos): acha mecanismo que
falha, não estima nota.

    python -m neural.estresse_v3 --semente 20260924
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))
sys.path.insert(0, str(RAIZ / "dados_bracis"))

from neural import cobertura as COB  # noqa: E402
from neural import fabrica as F  # noqa: E402
from neural import ruido_v3 as R3  # noqa: E402

SAIDA = RAIZ / "dados_bracis" / "neural" / "estresse_v3"
X = F.MARCA
LISTAS = [
    f"Nesse sentido, confiram-se: {X}; {X}; {X}. Em 2019, o STJ julgou 412.556 processos, "
    "conforme o relatório anual, o que não altera a conclusão.",
    f"A jurisprudência é pacífica ({X}; {X}). O Tribunal Superior Eleitoral, em 2022, "
    "recebeu 3.114 feitos, número que não se confunde com os precedentes citados.",
    f"Precedentes: {X}, {X} e {X}.\nPágina 3 de 12\nO servidor ingressou no cargo nº 4.512 em 1990.",
    f"Cito, entre outros, {X} e {X}; no mesmo sentido, {X}. O STF, na sessão de 2021, "
    "pautou 1.020 processos.",
]


def gerar(semente: int, versoes=("v1", "v2", "v3", "v4"), saida: Path = SAIDA, nome: str = "estresse_v3",
          ruido: str = "v3") -> Path:
    import importlib
    RR = importlib.import_module(f"neural.ruido_{ruido}")
    SAIDA = saida
    import gerar_cego as GC
    from caminhos import banco
    from indice_cabecalho import IndiceCanonico
    base = GC.TextoBase(GC.conectar())
    idx = IndiceCanonico(banco()).construir()
    doc2reg = dict(idx.registros)
    rng = random.Random(semente)
    regs = COB.registros(GC, base, versoes)
    cits = []
    for a in regs:
        ok_ids = COB.aceitos(a, doc2reg)
        for fam in rng.sample(sorted(RR.FAMILIAS), 3):
            limpo = COB.forma(rng, a, a["numero"], GC)
            texto, op = RR.FAMILIAS[fam](rng, limpo)
            sufixo = None
            if fam == "nota":                  # a chamada de nota fica FORA do span
                texto, sufixo = limpo, texto[len(limpo):]
            cits.append({"texto": texto, "sufixo": sufixo, "familia": "IDENT", "laya": "COMPLETA", "classe": "real",
                         "id": ok_ids, "nivel": 0, "fam": fam, "op3": op, "limpo3": limpo,
                         "registro": a["id"], "tribunal": a["tribunal"]})
    rng.shuffle(cits)
    pecas = F.carreadores()["bench"]
    (SAIDA / "txt").mkdir(parents=True, exist_ok=True)
    for p in (SAIDA / "txt").glob("*.txt"):
        p.unlink()
    linhas, meta, k = [], [], 0
    while cits:
        peca = LISTAS[k % len(LISTAS)] if k % 2 else pecas[k % len(pecas)]
        n = peca.count(X)
        lote, cits[:] = cits[:n], cits[n:]
        while len(lote) < n:
            lote.append(dict(lote[0]) if lote else None)
        texto, spans = F.montar(peca, lote, rng, 0)
        doc = f"est3_{k:04d}"
        (SAIDA / "txt" / f"{doc}.txt").write_text(texto, encoding="utf-8", newline="")
        vistos = set()
        for j, s in enumerate(x for x in spans if x.get("classe")):
            if (s["inicio"], s["fim"]) in vistos:
                continue
            vistos.add((s["inicio"], s["fim"]))
            cid = f"{doc}_c{j + 1:02d}"
            linhas.append({"nivel": 1, "documento_id": doc, "citacao_id": cid,
                           "inicio": s["inicio"], "fim": s["fim"],
                           "trecho": texto[s["inicio"]:s["fim"]].replace("\n", "\\n"),
                           "tipo": "jurisprudencia", "classificacao": s["classe"],
                           "id_canonico": s["id"] or ""})
            meta.append({"citacao_id": cid, "familia": s["fam"], "registro": s["registro"],
                         "tribunal": s["tribunal"], "ruido": s["op3"], "texto_limpo": s["limpo3"]})
        k += 1
    with (SAIDA / "goldenset.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    (SAIDA / "goldenset_meta.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in meta) + "\n", encoding="utf-8")
    (SAIDA / "MANIFESTO.json").write_text(json.dumps({
        "nome": nome, "semente": semente, "registros": len(regs), "documentos": k,
        "citacoes": len(linhas), "familias": Counter(m["familia"] for m in meta),
        "uso": "DESENVOLVIMENTO (registros dos cegos gastos); não estima nota",
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [SAIDA / "goldenset.csv", *sorted((SAIDA / "txt").glob("*.txt"))]},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return SAIDA


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semente", type=int, default=20260924)
    ap.add_argument("--versoes", default="v1,v2,v3,v4")
    ap.add_argument("--nome", default="estresse_v3")
    ap.add_argument("--ruido", default="v3", help="módulo neural.ruido_<x> com FAMILIAS")
    a = ap.parse_args()
    p = gerar(a.semente, tuple(a.versoes.split(",")), SAIDA.parent / a.nome, a.nome, a.ruido)
    print(json.loads((p / "MANIFESTO.json").read_text(encoding="utf-8"))["familias"], "->", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
