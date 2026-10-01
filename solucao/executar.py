"""Ponto de entrada da avaliação final: base + pasta de .txt -> arquivo de submissão.

    bash run.sh <caminho_db> <pasta_txt> <arquivo_saida>
    python -m solucao.executar --db <caminho_db> --txt <pasta_txt> --saida <arquivo_saida>

1. Lê a base recebida (`.db` no formato original) e monta o índice canônico em
   memória: números próprios e cadeia de classes de cada acórdão, e as tabelas de
   súmulas e dispositivos lidas dos cabeçalhos (`normativos.carregar_da_base`).
   É todo o "enriquecimento" da base, refeito a cada execução a partir do db
   original; nada vem do db de desenvolvimento.
2. Prediz cada `<documento_id>.txt` com o braço híbrido (regras + detector +
   Laya + índice), a MESMA função medida em `neural.avaliar`
   (`neural.bracos.Hibrido.prever`).
3. Escreve o CSV no formato do Kaggle (`documento_id,citacoes`), um documento
   por linha, `-` quando não há citação.

Rede de segurança: se o braço neural não carregar (pesos ausentes, GPU
indisponível), ou falhar num documento, aquele trecho sai pelas regras
(`pipeline.prever_texto`, CPU) com um aviso em stderr. `--estrito` desliga isso.
Execução determinística: sementes fixas, `eval()`, sem amostragem.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import random
import sys
import time
import traceback
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ))

from indice_cabecalho import IndiceCanonico  # noqa: E402
from pipeline import celula_submissao, prever_texto  # noqa: E402

SEMENTE = 20260930


def fixar_sementes() -> None:
    random.seed(SEMENTE)
    try:
        import numpy as np
        np.random.seed(SEMENTE)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(SEMENTE)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def ler_texto(arq: Path) -> str:
    try:
        return arq.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(f"AVISO: {arq.name} não é UTF-8; lido como latin-1", file=sys.stderr)
        return arq.read_text(encoding="latin-1")


def aviso(msg: str) -> None:
    print(f"AVISO: {msg}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True, help="caminho do .db (formato original)")
    ap.add_argument("--txt", type=Path, required=True, help="pasta com <documento_id>.txt")
    ap.add_argument("--saida", type=Path, required=True, help="arquivo CSV de saída")
    ap.add_argument("--braco", choices=["hibrido", "regras"], default="hibrido")
    ap.add_argument("--estrito", action="store_true", help="falha em vez de cair para as regras")
    args = ap.parse_args(argv)

    t0 = time.time()
    fixar_sementes()
    if not args.txt.is_dir():
        raise SystemExit(f"pasta de textos não encontrada: {args.txt}")
    arquivos = sorted(args.txt.glob("*.txt"))
    if not arquivos:
        aviso(f"nenhum .txt em {args.txt}")

    indice = IndiceCanonico(args.db).construir()
    rel = indice.relatorio_normativos
    print(f"base: {args.db} ({len(indice.registros)} registros; "
          f"{rel['sumulas']} súmulas, {rel['dispositivos']} dispositivos lidos do cabeçalho)", flush=True)
    if rel["ilegiveis"]:
        aviso(f"registros normativos sem cabeçalho legível (ficam sem resolução): {rel['ilegiveis']}")

    hib = None
    if args.braco == "hibrido":
        try:
            from neural.bracos import Hibrido, Neural
            hib = Hibrido(Neural(indice))
            from neural.detector import DEV
            print(f"braço: híbrido (dispositivo {DEV})", flush=True)
        except Exception:
            if args.estrito:
                raise
            traceback.print_exc()
            aviso("braço neural indisponível -> TODOS os documentos saem pelas regras")
    if hib is None:
        print("braço: regras", flush=True)

    por_doc: dict[str, list[dict]] = {}
    classes: collections.Counter = collections.Counter()
    for arq in arquivos:
        texto = ler_texto(arq)
        preds = None
        if hib is not None:
            try:
                preds = hib.prever(texto)
            except Exception:
                if args.estrito:
                    raise
                traceback.print_exc()
                aviso(f"{arq.stem}: híbrido falhou -> regras neste documento")
        if preds is None:
            preds = prever_texto(texto, indice)
        por_doc[arq.stem] = preds
        classes.update(d["classificacao"] for d in preds)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with args.saida.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["documento_id", "citacoes"])
        for doc in sorted(por_doc):
            w.writerow([doc, celula_submissao(por_doc[doc]) or "-"])

    print(f"{len(por_doc)} documentos, {sum(len(v) for v in por_doc.values())} citações {dict(classes)}")
    print(f"saída: {args.saida}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
