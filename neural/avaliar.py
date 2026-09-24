"""Mede os braços (regras, neural, híbrido, híbrido com regras sabotadas) nos conjuntos.

    python -m neural.avaliar --bracos regras,neural,hibrido,sabotado \
        --conjuntos oficial,cego_v1,cego_v2,cego_v3,bench_normal,bench_extremo

Métrica oficial (kaggle_metric) via solucao.pipeline.medir. Grava
`dados_bracis/neural/medidas/<data>_<braco>_<conjunto>.json`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

from caminhos import banco  # noqa: E402
from gabarito import documentos, texto_do_documento  # noqa: E402
from indice_cabecalho import IndiceCanonico  # noqa: E402
from pipeline import medir, resumo  # noqa: E402

CONJUNTOS = {
    "oficial": RAIZ / "dados_bracis" / "oficial_v2",
    "cego_v1": RAIZ / "dados_bracis" / "cego_v1",
    "cego_v2": RAIZ / "dados_bracis" / "cego_v2",
    "cego_v3": RAIZ / "dados_bracis" / "cego_v3",
    "bench_normal": RAIZ / "dados_bracis" / "neural" / "bench_normal",
    "bench_extremo": RAIZ / "dados_bracis" / "neural" / "bench_extremo",
    "so_conjunto": RAIZ / "dados_bracis" / "neural" / "so_conjunto",
    "cobertura": RAIZ / "dados_bracis" / "neural" / "cobertura",
    "estresse_v3": RAIZ / "dados_bracis" / "neural" / "estresse_v3",
    "cobertura_v5": RAIZ / "dados_bracis" / "neural" / "cobertura_v5",
    "estresse_v3_v5": RAIZ / "dados_bracis" / "neural" / "estresse_v3_v5",
    "estresse_v4": RAIZ / "dados_bracis" / "neural" / "estresse_v4",
    # Lacrado até a medição final (23/09/2026); depois dela, GASTO.
    "cego_v4": RAIZ / "dados_bracis" / "cego_v4",
    # Lacrado até a medição única de 24/09/2026 (60 docs, 472 citações, registros
    # que nenhum cego tinha usado); depois dela, GASTO e entra na cobertura.
    "cego_v5": RAIZ / "dados_bracis" / "cego_v5",
}
MEDIDAS = RAIZ / "dados_bracis" / "neural" / "medidas"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bracos", default="regras,neural,hibrido,sabotado")
    ap.add_argument("--conjuntos", default=",".join(CONJUNTOS))
    ap.add_argument("--rotulo", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--detector", type=Path, default=None, help="pasta do detector (padrão: v2)")
    ap.add_argument("--laya", type=Path, default=None, help="pasta do verificador (padrão: v2)")
    a = ap.parse_args()
    indice = IndiceCanonico(banco()).construir()
    bracos = a.bracos.split(",")
    neural = hib = None
    if any(not b.startswith("regras") for b in bracos):
        from neural.bracos import Hibrido, Neural
        neural = Neural(indice, pasta_det=a.detector, pasta_ver=a.laya)
        hib = Hibrido(neural)
    from neural.bracos import prever_regras, prever_regras_sabotadas
    MEDIDAS.mkdir(parents=True, exist_ok=True)
    tabela = {}
    for nome in a.conjuntos.split(","):
        raiz = CONJUNTOS[nome]
        docs = documentos(raiz)
        for braco in bracos:
            t0 = time.time()
            # Mesmas sementes em todos os braços: `regras_sab` sofre EXATAMENTE a
            # sabotagem que o híbrido `sabotado` sofre, e `neural_sab` a de `sab_neural`.
            # Semente POR DOCUMENTO (desde c12): com um fluxo único, mudar o número
            # de spans de UM documento deslocava a sabotagem de todos os seguintes
            # (c12: 49 docs mudaram por isso) e o portão media ruído de sorteio.
            pred = {}
            for d in docs:
                rng = random.Random(f"1234:{d}")
                rng_n = random.Random(f"4321:{d}")
                texto = texto_do_documento(d, raiz)
                if braco == "regras":
                    pred[d] = prever_regras(texto, indice)
                elif braco == "regras_sab":
                    pred[d] = prever_regras_sabotadas(texto, indice, rng)
                elif braco == "neural":
                    pred[d] = neural.prever(texto)
                elif braco == "cabeca_a":
                    pred[d] = neural.prever_cabeca_a(texto)
                elif braco == "neural_sab":
                    pred[d] = neural.prever(texto, sabotagem=rng_n)
                elif braco == "hibrido":
                    pred[d] = hib.prever(texto)
                elif braco == "sabotado":
                    pred[d] = hib.prever(texto, sabotagem=rng)
                elif braco == "sab_neural":
                    pred[d] = hib.prever(texto, sabotagem_neural=rng_n)
                elif braco == "sab_ambos":
                    pred[d] = hib.prever(texto, sabotagem=rng, sabotagem_neural=rng_n)
                else:
                    raise SystemExit(f"braço desconhecido: {braco}")
            r = resumo(medir(pred, docs, raiz))
            tabela[(nome, braco)] = r["score_final"]
            (MEDIDAS / f"{a.rotulo}_{braco}_{nome}.json").write_text(
                json.dumps({"conjunto": nome, "braco": braco, "metrica": r,
                            "predicoes": {d: [{k: v for k, v in p.items() if k != "laya"} for p in ps]
                                          for d, ps in pred.items()}},
                           ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            niv = "  ".join(f"{k} {v['score']:.4f} (F1 {v['macro_f1']:.3f}, tau {v['tau']})"
                            for k, v in r.items() if k.startswith("N"))
            print(f"{nome:14s} {braco:9s} {r['score_final']:.6f}  {niv}  ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
