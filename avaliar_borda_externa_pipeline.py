"""Compara spans finais da pipeline em ouro humano externo ao BRACIS.

Os rótulos externos são apenas de span EXTERNAL_CASE; este diagnóstico não é
a nota oficial nem avalia classe/ID, pois o corpus não contém esses rótulos.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import laya
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experimentos"))
import bracis_pipeline_neural as P  # noqa: E402  (ex-scratch_executar_pipeline_bracis)
from gliner_paranoico.ensemble_borda import ProposerBorda  # noqa: E402


def iou(a, b, c, d):
    inter = max(0, min(b, d) - max(a, c))
    return inter / ((b - a) + (d - c) - inter) if inter else 0.0


def main():
    rows = pq.read_table(
        ROOT / "dataset_brasileiro/derivado/tagger/dataset/gold_externo_dev.parquet",
        columns=["doc_id", "texto", "spans_json", "verificado"]).to_pylist()
    rows = [r for r in rows if r["verificado"]][:20]
    indice = P.IndiceCanonico(P.banco()).construir()
    agent = laya.load(str(ROOT / "artifacts/laya_melhor/modelo"))
    duo = ProposerBorda(ROOT / "artifacts/v1_campeao",
                       ROOT / "artifacts/a_borda_mista_4060")
    resultados = {}
    for nome, proposer, modo in (("base", duo.geral, "conservador"),
                                 ("borda", duo, "paranoico")):
        total = hit = n_pred = 0
        fontes = {}
        for row in rows:
            pred, stats = P.prever_texto(row["texto"], proposer, agent, indice,
                                        modo_proposer=modo)
            golds = [g for g in json.loads(row["spans_json"] or "[]")
                     if g["rotulo"] == "EXTERNAL_CASE"]
            acertos = sum(any(iou(g["inicio"], g["fim"], d["inicio"], d["fim"]) >= .5
                              for d in pred) for g in golds)
            total += len(golds)
            hit += acertos
            n_pred += len(pred)
            fontes.setdefault(row["doc_id"], [0, 0])
            fontes[row["doc_id"]][0] += len(golds)
            fontes[row["doc_id"]][1] += acertos
        resultados[nome] = {"golds": total, "hits": hit, "recall_span": hit / total,
                            "predicoes": n_pred, "janelas": len(rows), "fontes": fontes}
        print(nome, {k: v for k, v in resultados[nome].items() if k != "fontes"},
              flush=True)
    saida = ROOT / "gliner_paranoico/checkpoints/a_borda_mista_4060/pipeline_externa.json"
    saida.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAIDA={saida}", flush=True)


if __name__ == "__main__":
    main()
