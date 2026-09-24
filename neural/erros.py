"""Lista os erros de uma medida (`dados_bracis/neural/medidas/<rotulo>_<braco>_<conjunto>.json`).

    python -m neural.erros --rotulo r1 --braco hibrido --conjunto cego_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

from caminhos import metrica  # noqa: E402
from gabarito import carregar, texto_do_documento  # noqa: E402
from neural.avaliar import CONJUNTOS, MEDIDAS  # noqa: E402


def erros(rotulo: str, braco: str, conjunto: str) -> list[dict]:
    km = metrica()
    raiz = CONJUNTOS[conjunto]
    med = json.loads((MEDIDAS / f"{rotulo}_{braco}_{conjunto}.json").read_text(encoding="utf-8"))
    ouro: dict[str, list] = {}
    for c in carregar(raiz):
        ouro.setdefault(c.documento_id, []).append(c)
    saida = []
    for doc, preds in med["predicoes"].items():
        texto = texto_do_documento(doc, raiz)
        g = [{"inicio": c.inicio, "fim": c.fim, "classe": c.classificacao, "c": c,
              "ids": {c.id_canonico} if c.id_canonico else set()} for c in ouro.get(doc, [])]
        p = [dict(x, classe=x["classificacao"],
                  id_canonico=str(x["id_canonico"]) if x["id_canonico"] is not None else None) for x in preds]
        pares, sem_g, sem_p = km._casar(g, p)
        for gi, pi in pares:
            a, b = g[gi], p[pi]
            if a["classe"] != b["classe"] or (a["classe"] == "real" and b["id_canonico"] not in a["ids"]):
                saida.append({"doc": doc, "erro": f"{a['classe']}->{b['classe']}", "ouro": a["c"].trecho,
                              "pred": b["trecho"], "rota": b.get("rota"), "origem": b.get("origem")})
        for gi in sem_g:
            saida.append({"doc": doc, "erro": f"perdida:{g[gi]['classe']}", "ouro": g[gi]["c"].trecho})
        casados = [g[gi] for gi, _ in pares]
        for pi in sem_p:
            if not any(km._contida(p[pi], x) for x in casados):
                saida.append({"doc": doc, "erro": f"espuria:{p[pi]['classe']}", "pred": p[pi]["trecho"],
                              "rota": p[pi].get("rota"), "origem": p[pi].get("origem")})
    return saida


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotulo", default="r1")
    ap.add_argument("--braco", default="hibrido")
    ap.add_argument("--conjunto", default="cego_v2")
    ap.add_argument("--max", type=int, default=40)
    a = ap.parse_args()
    lista = erros(a.rotulo, a.braco, a.conjunto)
    from collections import Counter
    print(Counter(e["erro"] for e in lista))
    for e in lista[:a.max]:
        print(f"{e['erro']:24s} ouro={e.get('ouro', '')[:60]!r:64s} pred={e.get('pred', '')[:60]!r} "
              f"{e.get('origem') or ''} {e.get('rota') or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
