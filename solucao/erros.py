"""Onde exatamente o score se perde — por citação, com a razão.

    python -m solucao.erros

A métrica devolve um número; isto devolve a lista de quem o derrubou. Cada
linha é uma citação do gabarito e o que aconteceu com ela:

```text
PERDIDA     o span não foi extraído          -> FN puro
CLASSE      span certo, classe errada        -> FN + FP (custa dobrado)
LINK        `real` certo, id_canonico errado -> FP de real
ESPURIA     previsão sem gold correspondente -> FP
```

O casamento é o mesmo `_casar` da métrica oficial (guloso por IoU >= 0,5), e
não uma reimplementação — senão a análise aponta um erro que o placar não vê.
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))

from classificar import classificar, indice_padrao  # noqa: E402
from extrair import extrair  # noqa: E402
from gabarito import carregar, documentos, texto_do_documento  # noqa: E402

RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
import kaggle_metric as KM  # noqa: E402


def main() -> int:
    indice = indice_padrao()
    cits = carregar(RAIZ)
    ouro = collections.defaultdict(list)
    for c in cits:
        ouro[c.documento_id].append(c)

    contas: collections.Counter = collections.Counter()
    linhas: list[str] = []
    espurias: list[str] = []

    for doc in documentos(RAIZ):
        texto = texto_do_documento(doc, RAIZ)
        decisoes = [classificar(s, indice, texto) for s in extrair(texto)]
        golds = [
            {"inicio": c.inicio, "fim": c.fim, "classe": c.classificacao,
             "doc_ids": {str(c.id_canonico)} if c.id_canonico else set(),
             "trecho": c.trecho, "nivel": c.nivel}
            for c in sorted(ouro[doc], key=lambda x: x.inicio)
        ]
        preds = [
            {"inicio": d.inicio, "fim": d.fim, "classe": d.classificacao,
             "id_canonico": str(d.id_canonico) if d.id_canonico is not None else "",
             "trecho": d.trecho, "rota": d.rota}
            for d in decisoes
        ]
        pares, sem_par_g, sem_par_p = KM._casar(golds, preds)

        for gi, pi in pares:
            g, p = golds[gi], preds[pi]
            if g["classe"] != p["classe"]:
                contas[f"CLASSE {g['classe']}->{p['classe']}"] += 1
                linhas.append(
                    f"CLASSE  n{g['nivel']} {g['classe']:>10} -> {p['classe']:<10} "
                    f"[{p['rota']}] {g['trecho'][:52]!r}"
                )
            elif g["classe"] == "real" and p["id_canonico"] not in g["doc_ids"]:
                contas["LINK errado"] += 1
                linhas.append(
                    f"LINK    n{g['nivel']} esperado {sorted(g['doc_ids'])} "
                    f"veio {p['id_canonico']!r} {g['trecho'][:52]!r}"
                )
            else:
                contas["OK"] += 1

        for gi in sem_par_g:
            g = golds[gi]
            contas[f"PERDIDA {g['classe']}"] += 1
            linhas.append(f"PERDIDA n{g['nivel']} {g['classe']:>10}    {g['trecho'][:60]!r}")

        casados = [golds[gi] for gi, _ in pares]
        for pi in sem_par_p:
            p = preds[pi]
            if any(KM._contida(p, g) for g in casados):
                contas["extra tolerada"] += 1
                continue
            contas[f"ESPURIA {p['classe']}"] += 1
            espurias.append(f"ESPURIA {p['classe']:>10} [{p['rota']}] {p['trecho'][:56]!r}")

    print("=== contagem ===")
    for k, v in contas.most_common():
        print(f"  {v:>4}  {k}")
    print(f"\n=== {len(linhas)} erros sobre gold ===")
    for l in linhas:
        print(" ", l)
    print(f"\n=== {len(espurias)} espúrias ===")
    for l in espurias[:30]:
        print(" ", l)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
