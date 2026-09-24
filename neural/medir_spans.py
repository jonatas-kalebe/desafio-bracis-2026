"""Recall/precisão de SPAN do detector (IoU >= 0,5, sem classe) nos conjuntos de avaliação.

    python -m neural.medir_spans --conjuntos oficial,cego_v1,cego_v2,cego_v3,bench_normal,bench_extremo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

from gabarito import carregar, documentos, texto_do_documento  # noqa: E402
from neural import detector as D  # noqa: E402
from neural.avaliar import CONJUNTOS  # noqa: E402


def _iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    uni = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / uni if uni else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjuntos", default="oficial,cego_v1,cego_v2,cego_v3,bench_normal,bench_extremo")
    ap.add_argument("--mostrar", type=int, default=0, help="quantas perdidas listar por conjunto")
    a = ap.parse_args()
    m, tok, cfg = D.carregar()
    m.to("cuda").eval()
    for nome in a.conjuntos.split(","):
        raiz = CONJUNTOS[nome]
        ouro: dict[str, list] = {}
        for c in carregar(raiz):
            ouro.setdefault(c.documento_id, []).append((c.inicio, c.fim, c.trecho))
        for cab in ("B", "A"):
            tp = fp = fn = 0
            perdidas = []
            for d in documentos(raiz):
                t = texto_do_documento(d, raiz)
                marcas = D.marcas_de_regras(t) if cab == "A" else None
                pred = [(p["inicio"], p["fim"]) for p in D.prever(m, tok, t, marcas, cabeca=cab,
                                                                  max_len=cfg["max_len"])]
                g = ouro.get(d, [])
                usados = set()
                for p in pred:
                    j = next((i for i, x in enumerate(g) if i not in usados and _iou(p, x[:2]) >= 0.5), None)
                    if j is None:
                        fp += 1
                    else:
                        usados.add(j); tp += 1
                fn += len(g) - len(usados)
                perdidas += [x[2] for i, x in enumerate(g) if i not in usados]
            pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
            print(f"{nome:14s} cabeça {cab}: P {pr:.3f} R {rc:.3f} F1 {2 * pr * rc / max(1e-9, pr + rc):.3f}"
                  f"  (tp {tp} fp {fp} fn {fn})", flush=True)
            for x in perdidas[:a.mostrar]:
                print("      perdida:", repr(x[:90]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
