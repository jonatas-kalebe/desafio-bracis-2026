"""Resultado por FAMÍLIA de caso (goldenset_meta.jsonl): onde a pipeline falha.

    python -m neural.analise --rotulo c1 --braco hibrido --conjunto cobertura [--exemplos 5]

Para cada citação do gabarito: ok | perdida | classe errada (esperada->predita) |
id errado. Agrupa pela coluna `familia` (ou `forma`) do meta.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

from caminhos import metrica  # noqa: E402
from gabarito import carregar, texto_do_documento  # noqa: E402
from neural.avaliar import CONJUNTOS, MEDIDAS  # noqa: E402


def desfechos(rotulo: str, braco: str, conjunto: str) -> list[dict]:
    km = metrica()
    raiz = CONJUNTOS[conjunto]
    meta = {}
    p_meta = raiz / "goldenset_meta.jsonl"
    if p_meta.exists():
        for l in p_meta.read_text(encoding="utf-8").splitlines():
            if l.strip():
                m = json.loads(l)
                meta[m["citacao_id"]] = m
    med = json.loads((MEDIDAS / f"{rotulo}_{braco}_{conjunto}.json").read_text(encoding="utf-8"))
    ouro = defaultdict(list)
    for c in carregar(raiz):
        ouro[c.documento_id].append(c)
    saida = []
    for doc, preds in med["predicoes"].items():
        g = [{"inicio": c.inicio, "fim": c.fim, "classe": c.classificacao, "c": c,
              "ids": set((c.id_canonico or "").split(":")) - {""}} for c in ouro.get(doc, [])]
        p = [dict(x, classe=x["classificacao"]) for x in preds]
        pares, sem_g, _ = km._casar(g, p)
        par = dict(pares)
        texto = None
        for gi, gg in enumerate(g):
            c = gg["c"]
            m = meta.get(c.citacao_id, {})
            fam = m.get("familia") or m.get("forma") or "?"
            if gi not in par:
                res, pred = "perdida", None
            else:
                pr = p[par[gi]]
                pred = pr
                if pr["classe"] != gg["classe"]:
                    res = f"{gg['classe']}->{pr['classe']}"
                elif gg["classe"] == "real" and str(pr["id_canonico"]) not in gg["ids"]:
                    res = "id_errado"
                else:
                    res = "ok"
            if res != "ok" and texto is None:
                texto = texto_do_documento(doc, raiz)
            saida.append({"doc": doc, "cid": c.citacao_id, "familia": fam, "res": res,
                          "ouro": c.trecho, "pred": (pred or {}).get("trecho"), "rota": (pred or {}).get("rota"),
                          "origem": (pred or {}).get("origem"), "meta": m,
                          "contexto": texto[max(0, c.inicio - 40):c.fim + 40] if res != "ok" else None})
    return saida


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotulo", required=True)
    ap.add_argument("--braco", default="hibrido")
    ap.add_argument("--conjunto", default="cobertura")
    ap.add_argument("--exemplos", type=int, default=4)
    a = ap.parse_args()
    ds = desfechos(a.rotulo, a.braco, a.conjunto)
    por = defaultdict(Counter)
    for d in ds:
        por[d["familia"]][d["res"]] += 1
    for fam, c in sorted(por.items()):
        tot = sum(c.values())
        print(f"{fam:16s} ok {c['ok']}/{tot} ({c['ok'] / tot:.1%})  " +
              "  ".join(f"{k}:{v}" for k, v in c.most_common() if k != "ok"))
    exemplos = defaultdict(list)
    for d in ds:
        if d["res"] != "ok" and len(exemplos[(d["familia"], d["res"])]) < a.exemplos:
            exemplos[(d["familia"], d["res"])].append(d)
    for (fam, res), lst in sorted(exemplos.items()):
        print(f"\n== {fam} / {res}")
        for d in lst:
            print(f"  ouro={d['ouro'][:70]!r} pred={(d['pred'] or '')[:70]!r} {d['rota']} {d['origem'] or ''}")
            print(f"     ctx={d['contexto']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
