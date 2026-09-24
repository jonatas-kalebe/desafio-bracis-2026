"""Lista os erros residuais da pipeline completa na metade de ajuste.

Este utilitario nunca le a metade lacrada. Ele existe para transformar a
metrica agregada em causas concretas (span, classe ou vinculo canonico).
"""
from __future__ import annotations

import json
import sys
from copy import deepcopy
from collections import Counter, defaultdict
from pathlib import Path

import laya

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experimentos"))
import bracis_pipeline_neural as P  # noqa: E402  (ex-scratch_executar_pipeline_bracis)


class SemProposer:
    def propor(self, texto: str, modo: str = "neural") -> list[dict]:
        return []


def main() -> None:
    indice = P.IndiceCanonico(P.banco()).construir()
    agent = laya.load(str(ROOT / "artifacts/laya_melhor/modelo"))
    pred, _ = P.executar_pipeline(SemProposer(), agent, indice)

    contrafactuais = {}
    for confianca in (0.90, 0.95, 0.98, 0.99):
        variante = deepcopy(pred)
        for decisoes in variante.values():
            for d in decisoes:
                d["confianca"] = confianca
        contrafactuais[f"uniforme_{confianca:.2f}"] = P.avaliar_no_kaggle(variante)

    ouro = defaultdict(list)
    docs = set(P.documentos_da_parte("ajuste"))
    for cit in P.carregar():
        if cit.documento_id in docs:
            ouro[cit.documento_id].append({
                "inicio": cit.inicio, "fim": cit.fim,
                "classe": cit.classificacao,
                "doc_ids": {str(cit.id_canonico)} if cit.id_canonico else set(),
                "trecho": cit.trecho, "nivel": cit.nivel,
            })

    erros = []
    contagem = Counter()
    for doc in sorted(docs):
        golds = ouro[doc]
        preds = pred.get(doc, [])
        pares, sem_gold, sem_pred = P.KM._casar(golds, preds)
        for gi, pi in pares:
            g, p = golds[gi], preds[pi]
            if g["classe"] != p["classificacao"]:
                tipo = f"classe:{g['classe']}->{p['classificacao']}"
            elif g["classe"] == "real" and str(p.get("id_canonico") or "") not in g["doc_ids"]:
                tipo = "id_canonico"
            else:
                continue
            contagem[tipo] += 1
            erros.append({"tipo": tipo, "documento_id": doc, "ouro": g, "pred": p,
                          "iou": P.KM._iou(g, p)})
        for gi in sem_gold:
            g = golds[gi]
            tipo = f"perdida:{g['classe']}"
            contagem[tipo] += 1
            erros.append({"tipo": tipo, "documento_id": doc, "ouro": g})
        casados = [golds[gi] for gi, _ in pares]
        for pi in sem_pred:
            p = preds[pi]
            if any(P.KM._contida(p, g) for g in casados):
                continue
            tipo = f"espuria:{p['classificacao']}"
            contagem[tipo] += 1
            erros.append({"tipo": tipo, "documento_id": doc, "pred": p})

    saida = ROOT / "bracis/medidas/diagnostico_pipeline_ajuste_20260922.json"
    saida.write_text(json.dumps({"parte": "ajuste", "contagem": contagem,
                                 "contrafactuais_confianca": contrafactuais,
                                 "erros": erros}, ensure_ascii=False, indent=2,
                                default=lambda x: sorted(x) if isinstance(x, set) else str(x)),
                     encoding="utf-8")
    print(json.dumps(dict(contagem), ensure_ascii=False, indent=2))
    for nome, metrica in contrafactuais.items():
        print(nome, round(metrica["score_final"], 6))
    for erro in erros:
        trecho = erro.get("ouro", erro.get("pred", {})).get("trecho", "")
        print(erro["tipo"], erro["documento_id"], repr(trecho[:160]))
    print(f"SAIDA={saida}")


if __name__ == "__main__":
    main()
