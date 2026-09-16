"""Extrai, classifica, resolve e grava os JSONs + `submission.csv`.

    python -m solucao.gerar_submissao                      # gera e mede o AJUSTE
    python -m solucao.gerar_submissao --saida entregas/    # idem, noutra pasta
    python -m solucao.gerar_submissao --sem-medir          # só gera

Roda o pipeline inteiro sobre os documentos que existirem em `txt/` e, quando
o goldenset cobre esses documentos, mede com a **métrica oficial**
(`kaggle_metric.py`) em vez de uma reimplementação. Medir com a métrica de
casa e submeter com a deles é como o placar diverge sem ninguém perceber.

A medição é da metade **AJUSTE** por padrão. Medir os 26 documentos de uma vez
seria a corrida confirmatória do lacre, que acontece uma vez só e passa por
`abrir_lacrado.py` — por isso `--parte tudo` existe, avisa, e não é o padrão.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))

from classificar import Decisao, classificar, indice_padrao  # noqa: E402
from extrair import extrair  # noqa: E402
from gabarito import carregar, documentos, texto_do_documento  # noqa: E402

RAIZ = AQUI.parent


def decidir(documento_id: str, indice) -> list[Decisao]:
    texto = texto_do_documento(documento_id, RAIZ)
    return [classificar(s, indice, texto) for s in extrair(texto)]


def como_json(documento_id: str, decisoes: list[Decisao]) -> dict:
    return {
        "documento_id": documento_id,
        "citacoes": [
            {
                "inicio": d.inicio,
                "fim": d.fim,
                "trecho": d.trecho,
                "tipo": d.tipo,
                "classificacao": d.classificacao,
                "resolucao": ({"id_canonico": d.id_canonico}
                              if d.id_canonico is not None else {}),
                "confianca": round(d.confianca, 4),
            }
            for d in decisoes
        ],
    }


def _celula(decisoes: list[Decisao]) -> str:
    partes = [
        f"{d.inicio},{d.fim},{d.classificacao},"
        f"{d.id_canonico if d.id_canonico is not None else '-'},"
        f"{d.confianca:.4f}"
        for d in decisoes
    ]
    return "|".join(partes) if partes else "-"


def medir(por_doc: dict[str, list[Decisao]], parte: str = "ajuste") -> dict | None:
    """Roda a métrica oficial contra o goldenset, na metade pedida."""
    try:
        import pandas as pd

        sys.path.insert(0, str(RAIZ))
        import kaggle_metric as KM
    except Exception as e:  # pandas ausente não pode impedir a geração
        return {"erro": f"{type(e).__name__}: {e}"}

    cits = carregar(RAIZ)
    if parte != "tudo":
        from particao import documentos_da_parte
        da_parte = documentos_da_parte(parte)
        cits = [c for c in cits if c.documento_id in da_parte]
    ouro: dict[str, list] = collections.defaultdict(list)
    nivel: dict[str, int] = {}
    for c in cits:
        nivel[c.documento_id] = c.nivel
        ouro[c.documento_id].append(c)

    linhas_sol, linhas_sub = [], []
    for doc in sorted(ouro):
        partes = []
        for c in sorted(ouro[doc], key=lambda x: x.inicio):
            ids = c.id_canonico or "-"
            partes.append(f"{c.inicio},{c.fim},{c.classificacao},{ids}")
        linhas_sol.append((doc, nivel[doc], "|".join(partes) or "-"))
        linhas_sub.append((doc, _celula(por_doc.get(doc, []))))

    sol = pd.DataFrame(linhas_sol, columns=["documento_id", "nivel", "citacoes"])
    sub = pd.DataFrame(linhas_sub, columns=["documento_id", "citacoes"])
    return KM.avaliar(sol, sub)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", default="entregas", help="pasta dos JSONs")
    ap.add_argument("--csv", default="submission.csv")
    ap.add_argument("--sem-medir", action="store_true")
    ap.add_argument("--parte", default="ajuste", choices=("ajuste", "tudo"),
                    help="metade do goldenset usada na medição (padrão: ajuste)")
    args = ap.parse_args()

    indice = indice_padrao()
    destino = RAIZ / args.saida
    destino.mkdir(parents=True, exist_ok=True)

    por_doc: dict[str, list[Decisao]] = {}
    rotas: collections.Counter = collections.Counter()
    classes: collections.Counter = collections.Counter()
    for doc in documentos(RAIZ):
        ds = decidir(doc, indice)
        por_doc[doc] = ds
        rotas.update(d.rota for d in ds)
        classes.update(d.classificacao for d in ds)
        (destino / f"{doc}.json").write_text(
            json.dumps(como_json(doc, ds), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    import csv

    with (RAIZ / args.csv).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["documento_id", "citacoes"])
        for doc in sorted(por_doc):
            w.writerow([doc, _celula(por_doc[doc])])

    print(f"{len(por_doc)} documentos -> {destino}")
    print(f"citações: {sum(len(v) for v in por_doc.values())}  {dict(classes)}")
    print(f"rotas: {dict(rotas.most_common())}")
    print(f"csv: {RAIZ / args.csv}")

    if not args.sem_medir:
        if args.parte == "tudo":
            print("ATENCAO: --parte tudo mede tambem a metade LACRADA. Isso e a",
                  "corrida confirmatoria, que acontece uma vez so - ver abrir_lacrado.py.",
                  file=sys.stderr)
        r = medir(por_doc, args.parte)
        print()
        print(f"=== métrica oficial (metade {args.parte}) ===")
        print(json.dumps(r, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
