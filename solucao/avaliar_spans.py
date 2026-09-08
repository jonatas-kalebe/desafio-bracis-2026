"""Mede o extrator contra o gabarito — recall e precisão de SPAN, por IoU>=0,5.

O span é o gargalo do desafio: "quem não entrega o span de uma citação não
consegue classificá-la, e isso conta como erro de recall". Então mede-se isso
antes de investir em classificação — otimizar classe sobre spans ruins é gastar
esforço no lugar errado.
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extrair import extrair  # noqa: E402
from gabarito import carregar, documentos, texto_do_documento  # noqa: E402


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0:
        return 0.0
    uniao = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / uniao if uniao else 0.0


def main() -> int:
    cits = carregar()
    por_doc = collections.defaultdict(list)
    for c in cits:
        por_doc[c.documento_id].append(c)

    casados = falta = sobra = 0
    por_classe = collections.Counter()
    perdidas_por_classe = collections.Counter()
    exemplos_perdidos: list[str] = []
    exemplos_sobra: list[str] = []

    for doc in documentos():
        texto = texto_do_documento(doc)
        preds = [(s.inicio, s.fim, s.familia) for s in extrair(texto)]
        golds = [(c.inicio, c.fim, c) for c in por_doc[doc]]
        usados = set()
        for gi, gf, c in golds:
            por_classe[c.classificacao] += 1
            melhor, melhor_v = None, 0.0
            for k, (pi, pf, fam) in enumerate(preds):
                if k in usados:
                    continue
                v = iou((gi, gf), (pi, pf))
                if v >= 0.5 and v > melhor_v:
                    melhor, melhor_v = k, v
            if melhor is None:
                falta += 1
                perdidas_por_classe[c.classificacao] += 1
                if len(exemplos_perdidos) < 12:
                    exemplos_perdidos.append(
                        f"[{c.classificacao}/{c.nivel}] {c.trecho[:58]!r}")
            else:
                usados.add(melhor)
                casados += 1
        for k, (pi, pf, fam) in enumerate(preds):
            if k not in usados:
                sobra += 1
                if len(exemplos_sobra) < 12:
                    exemplos_sobra.append(f"[{fam}] {texto[pi:pf][:58]!r}")

    total_ouro = sum(por_classe.values())
    rec = casados / total_ouro if total_ouro else 0
    prec = casados / (casados + sobra) if (casados + sobra) else 0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0
    print(f"gabarito       {total_ouro}")
    print(f"casados        {casados}")
    print(f"perdidos       {falta}")
    print(f"falsos pos.    {sobra}")
    print(f"recall  span   {rec:.3f}")
    print(f"precisao span  {prec:.3f}")
    print(f"F1      span   {f1:.3f}")
    print()
    print("perdidos por classe:")
    for cl in sorted(por_classe):
        p = perdidas_por_classe[cl]
        print(f"  {cl:12} {p:>3} de {por_classe[cl]:>3}"
              f"  ({100 * p / por_classe[cl]:.0f}% perdido)")
    print()
    print("exemplos PERDIDOS:")
    for e in exemplos_perdidos:
        print("  ", e)
    print()
    print("exemplos de FALSO POSITIVO:")
    for e in exemplos_sobra:
        print("  ", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
