"""Lista os erros residuais da pipeline por documento (classe, id, perdida, espúria).

Uso: python -m solucao.diagnostico --parte lacrado|ajuste|todos
O lacrado foi declarado GASTO em 23/09/2026: todos os 26 são desenvolvimento.
Serve para classificar erros por TIPO (mecanismo), nunca para criar exceção
para um documento.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from caminhos import banco, metrica  # noqa: E402
from gabarito import carregar, documentos, texto_do_documento  # noqa: E402
from indice_cabecalho import IndiceCanonico  # noqa: E402
from particao import documentos_da_parte  # noqa: E402
from pipeline import prever_texto  # noqa: E402


def erros(docs, indice) -> list[dict]:
    km = metrica()
    ouro: dict[str, list[dict]] = {d: [] for d in docs}
    for c in carregar():
        if c.documento_id in ouro:
            ouro[c.documento_id].append({"inicio": c.inicio, "fim": c.fim,
                                         "classe": c.classificacao, "trecho": c.trecho,
                                         "doc_ids": {str(c.id_canonico)} if c.id_canonico else set()})
    saida = []
    for doc in sorted(docs):
        texto = texto_do_documento(doc)
        g = ouro[doc]
        p = [dict(d, classe=d["classificacao"],
                  id_canonico=str(d["id_canonico"]) if d["id_canonico"] is not None else None)
             for d in prever_texto(texto, indice)]
        pares, sem_gold, sem_pred = km._casar(g, p)
        for gi, pi in pares:
            a, b = g[gi], p[pi]
            if a["classe"] != b["classe"]:
                saida.append({"doc": doc, "tipo": f"classe {a['classe']}->{b['classe']}",
                              "trecho": a["trecho"], "rota": b["rota"]})
            elif a["classe"] == "real" and b["id_canonico"] not in a["doc_ids"]:
                saida.append({"doc": doc, "tipo": "id_errado", "trecho": a["trecho"],
                              "rota": b["rota"], "pred_id": b["id_canonico"],
                              "ouro_id": sorted(a["doc_ids"])})
        for gi in sem_gold:
            saida.append({"doc": doc, "tipo": f"perdida:{g[gi]['classe']}", "trecho": g[gi]["trecho"]})
        casados = [g[gi] for gi, _ in pares]
        for pi in sem_pred:
            if not any(km._contida(p[pi], x) for x in casados):
                saida.append({"doc": doc, "tipo": f"espuria:{p[pi]['classe']}",
                              "trecho": texto[p[pi]["inicio"]:p[pi]["fim"]], "rota": p[pi]["rota"]})
    return saida


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", choices=["ajuste", "lacrado", "todos"], default="todos")
    a = ap.parse_args()
    docs = documentos() if a.parte == "todos" else sorted(documentos_da_parte(a.parte))
    indice = IndiceCanonico(banco()).construir()
    lista = erros(docs, indice)
    for e in lista:
        extra = {k: v for k, v in e.items() if k not in ("doc", "tipo", "trecho")}
        print(f"{e['tipo']:28s} {e['doc']}  {e['trecho'][:90]!r}  {extra}")
    print(f"TOTAL_ERROS={len(lista)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
