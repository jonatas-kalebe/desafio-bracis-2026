"""Avalia a pipeline no piloto canonico, sem ler goldenset BRACIS.

Uso: python bracis/avaliar_piloto_tst.py --dados bracis/piloto_organico_tst/dev.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import laya  # noqa: E402
import pandas as pd  # noqa: E402
sys.path.insert(0, str(ROOT / "experimentos"))
import bracis_pipeline_neural as P  # noqa: E402  (ex-scratch_executar_pipeline_bracis)


class SemProposer:
    def propor(self, texto: str, modo: str = "conservador") -> list[dict]:
        return []


def avaliar(dados: Path, com_v1: bool = False,
            abrir_auditoria: bool = False) -> dict:
    if dados.stem == "auditoria" and not abrir_auditoria:
        raise ValueError("auditoria reservada; use --abrir-auditoria somente apos congelar o modelo")
    itens = [json.loads(l) for l in dados.read_text(encoding="utf-8").splitlines() if l]
    indice = P.IndiceCanonico(P.banco()).construir()
    agent = laya.load(str(ROOT / "artifacts" / "laya_melhor" / "modelo"))
    proposer = P.ProposerCustom(ROOT / "artifacts" / "v1_campeao") if com_v1 else SemProposer()
    stats = Counter()
    linhas_sol, linhas_sub = [], []
    falhas = []
    t0 = time.time()
    for it in itens:
        ds, st = P.prever_texto(it["texto"], proposer, agent, indice)
        stats.update(st)
        for g in it["citacoes"]:
            proximas = [(P.iou(g["inicio"], g["fim"], d["inicio"], d["fim"]), d) for d in ds]
            acertou = any(v >= .5 and d["classificacao"] == g["classificacao"] and
                          (g["classificacao"] != "real" or d["id_canonico"] == g["id_canonico"])
                          for v, d in proximas)
            if not acertou:
                v, perto = max(proximas, key=lambda x: x[0], default=(0, None))
                falhas.append({"documento_id": it["documento_id"], "variante": it["variante"],
                               "esperado": g, "iou_mais_proxima": round(v, 4),
                               "mais_proxima": perto})
        gold = "|".join(
            f"{g['inicio']},{g['fim']},{g['classificacao']},{g['id_canonico'] if g['id_canonico'] is not None else '-'}"
            for g in it["citacoes"])
        pred = "|".join(
            f"{d['inicio']},{d['fim']},{d['classificacao']},{d['id_canonico'] if d['id_canonico'] is not None else '-'},"
            f"{d['confianca']:.4f}" for d in ds) or "-"
        linhas_sol.append((it["documento_id"], it["nivel"], gold))
        linhas_sub.append((it["documento_id"], pred))
    sol = pd.DataFrame(linhas_sol, columns=["documento_id", "nivel", "citacoes"])
    sub = pd.DataFrame(linhas_sub, columns=["documento_id", "citacoes"])
    m = P.KM.avaliar(sol, sub)
    return {"origem": str(dados), "n_documentos": len(itens), "com_v1": com_v1,
            "auditoria_aberta": dados.stem == "auditoria",
            "segundos_inferencia": round(time.time() - t0, 3),
            "stats": dict(stats), "falhas": falhas, "metricas": m}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dados", type=Path, required=True)
    ap.add_argument("--com-v1", action="store_true")
    ap.add_argument("--abrir-auditoria", action="store_true",
                    help="confirma que a arquitetura foi congelada e abre a reserva uma vez")
    ap.add_argument("--saida", type=Path)
    a = ap.parse_args()
    res = avaliar(a.dados, a.com_v1, a.abrir_auditoria)
    if a.saida:
        a.saida.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
