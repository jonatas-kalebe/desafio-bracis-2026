"""Confere um `submission.csv` como o Kaggle faria, antes de subir.

    python -m solucao.validar_submissao bracis/submission.csv

1. mesmo cabeçalho e mesmos `documento_id` do `sample_submission.csv` oficial;
2. cada célula parseia pelo parser OFICIAL (`kaggle_metric._parse_submission_cell`
   levanta ParticipantVisibleError no que o Kaggle recusaria) e todo offset cabe
   no texto do documento;
3. `score()` oficial contra o gabarito da release (`solution` montada no formato
   `documento_id, nivel, citacoes` com `doc_ids`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from caminhos import metrica, raiz_dados  # noqa: E402
from gabarito import carregar  # noqa: E402


def solution_df(raiz: Path):
    import pandas as pd
    por_doc: dict[str, list[str]] = {}
    nivel: dict[str, int] = {}
    for c in carregar(raiz):
        por_doc.setdefault(c.documento_id, []).append(
            f"{c.inicio},{c.fim},{c.classificacao},{c.id_canonico or '-'}")
        nivel[c.documento_id] = c.nivel
    return pd.DataFrame([{"documento_id": d, "nivel": nivel[d], "citacoes": "|".join(v)}
                         for d, v in sorted(por_doc.items())])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    a = ap.parse_args()
    import pandas as pd
    raiz = raiz_dados()
    km = metrica()

    with (raiz / "sample_submission.csv").open(encoding="utf-8") as fh:
        amostra = list(csv.DictReader(fh))
    with a.csv.open(encoding="utf-8") as fh:
        leitor = csv.DictReader(fh)
        cab, linhas = leitor.fieldnames, list(leitor)
    assert cab == ["documento_id", "citacoes"], f"cabeçalho {cab}"
    ids_amostra = [r["documento_id"] for r in amostra]
    ids = [r["documento_id"] for r in linhas]
    assert sorted(ids) == sorted(ids_amostra), "documento_id diferentes do sample_submission"
    assert len(ids) == len(set(ids)), "documento_id repetido"

    n_cit = 0
    for r in linhas:
        texto = (raiz / "txt" / f"{r['documento_id']}.txt").read_text(encoding="utf-8")
        for p in km._parse_submission_cell(r["citacoes"], r["documento_id"]):
            assert 0 <= p["inicio"] < p["fim"] <= len(texto), f"offset fora do texto: {r['documento_id']} {p}"
            assert p["confianca"] is None or 0.0 <= p["confianca"] <= 1.0
            n_cit += 1

    sol = solution_df(raiz)
    sub = pd.read_csv(a.csv, dtype=str, keep_default_na=False)
    det = km.avaliar(sol, sub, row_id="documento_id")
    nota = km.score(sol, sub, "documento_id")
    print(f"arquivo : {a.csv}  sha256 {hashlib.sha256(a.csv.read_bytes()).hexdigest()[:16]}")
    print(f"formato : OK — {len(linhas)} documentos (= sample_submission), {n_cit} citações, offsets no texto")
    print(f"score() oficial: {nota:.6f}")
    for k, v in sorted(det["niveis"].items()):
        if v:
            print(f"  N{k}: score {v['score']:.6f}  macroF1 {v['macro_f1']:.4f}  tau {v['tau']}  bônus {v['b']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
