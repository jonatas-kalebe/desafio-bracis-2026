"""Gera os JSONs + `submission.csv` com a pipeline vigente.

    python -m solucao.gerar_submissao                          # híbrido; txt/ da base vigente, gera e mede
    python -m solucao.gerar_submissao --txt <pasta> --sem-medir  # conjunto de teste do Kaggle
    python -m solucao.gerar_submissao --braco regras           # só regras + índice (sem GPU)

`--braco hibrido` (padrão): regras + detector (cabeças A/B) + Laya, com a mesma
decisão final (índice + normativos) — `neural.bracos.Hibrido.prever`, a MESMA
função medida em `neural.avaliar`. `--braco regras`: `pipeline.prever_texto`.
Não há um caminho de decisão só para a submissão. Quando o
goldenset cobre os documentos, mede com a **métrica oficial**
(`kaggle_metric.py` da release vigente, via `caminhos.metrica`).
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from caminhos import banco, raiz_dados  # noqa: E402
from gabarito import documentos  # noqa: E402
from indice_cabecalho import IndiceCanonico  # noqa: E402
from pipeline import celula_submissao, medir, prever_texto, resumo  # noqa: E402

RAIZ = AQUI.parent


def como_json(documento_id: str, preds: list[dict]) -> dict:
    return {
        "documento_id": documento_id,
        "citacoes": [
            {"inicio": d["inicio"], "fim": d["fim"], "trecho": d["trecho"],
             "tipo": d["tipo"], "classificacao": d["classificacao"],
             "resolucao": ({"id_canonico": d["id_canonico"]}
                           if d["id_canonico"] is not None else {}),
             "confianca": round(d["confianca"], 4)}
            for d in preds
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--txt", type=Path, help="pasta com <documento_id>.txt (padrão: txt/ da base vigente)")
    ap.add_argument("--saida", default="entregas", help="pasta dos JSONs")
    ap.add_argument("--csv", default="submission.csv")
    ap.add_argument("--sem-medir", action="store_true")
    ap.add_argument("--braco", choices=["hibrido", "regras"], default="hibrido")
    ap.add_argument("--detector", type=Path, default=None, help="pasta do detector (padrão: o vigente)")
    ap.add_argument("--laya", type=Path, default=None, help="pasta da Laya (padrão: a vigente)")
    args = ap.parse_args()

    pasta = args.txt or raiz_dados() / "txt"
    docs = sorted(p.stem for p in pasta.glob("*.txt")) if args.txt else documentos()
    indice = IndiceCanonico(banco()).construir()
    if args.braco == "hibrido":
        sys.path.insert(0, str(RAIZ))
        from neural.bracos import Hibrido, Neural
        hib = Hibrido(Neural(indice, pasta_det=args.detector, pasta_ver=args.laya))

        def prever(texto: str) -> list[dict]:
            return hib.prever(texto)
    else:
        def prever(texto: str) -> list[dict]:
            return prever_texto(texto, indice)
    destino = RAIZ / args.saida
    destino.mkdir(parents=True, exist_ok=True)

    por_doc: dict[str, list[dict]] = {}
    rotas: collections.Counter = collections.Counter()
    classes: collections.Counter = collections.Counter()
    for doc in docs:
        texto = (pasta / f"{doc}.txt").read_text(encoding="utf-8")
        preds = prever(texto)
        por_doc[doc] = preds
        rotas.update(d["rota"] for d in preds)
        classes.update(d["classificacao"] for d in preds)
        (destino / f"{doc}.json").write_text(
            json.dumps(como_json(doc, preds), ensure_ascii=False, indent=1), encoding="utf-8")

    with (RAIZ / args.csv).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["documento_id", "citacoes"])
        for doc in sorted(por_doc):
            w.writerow([doc, celula_submissao(por_doc[doc]) or "-"])

    print(f"braço: {args.braco}")
    print(f"base: {banco()}  ({len(indice.registros)} registros)")
    print(f"{len(por_doc)} documentos de {pasta} -> {destino}")
    print(f"citações: {sum(len(v) for v in por_doc.values())}  {dict(classes)}")
    print(f"rotas: {dict(rotas.most_common())}")
    print(f"csv: {RAIZ / args.csv}")

    if not args.sem_medir and not args.txt:
        print("\n=== métrica oficial (26 docs de desenvolvimento; lacrado GASTO) ===")
        print(json.dumps(resumo(medir(por_doc, docs)), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
