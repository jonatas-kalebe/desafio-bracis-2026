"""PORTÃO DE REGRESSÃO: uma candidata só substitui a campeã se NENHUM braço piorar
em NENHUM conjunto já medido.

    python -m neural.portao --base campea --candidato r25

`--base` é o rótulo das medidas da campeã (`dados_bracis/neural/medidas/<rotulo>_*`).
Para cada (conjunto, braço) presente na base, a candidata precisa ter a medida e
nota >= a da base (tolerância numérica 1e-9). Conjunto novo (só na candidata) não
reprova: vira linha de base da próxima rodada.

Braços que o portão protege — cada membro SOZINHO e juntos:
  regras (regex + índice), neural (cabeça B), cabeca_a (cabeça A com as marcas das
  regras), hibrido, sabotado (regras falhando), sab_neural (neural falhando).
Saída != 0 quando reprova.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

from neural.avaliar import MEDIDAS  # noqa: E402

PROTEGIDOS = ("regras", "neural", "cabeca_a", "hibrido", "sabotado", "sab_neural")
TOL = 1e-9


def notas(rotulo: str) -> dict[tuple[str, str], float]:
    out = {}
    for p in MEDIDAS.glob(f"{rotulo}_*.json"):
        if p.name.endswith("_tabela.md"):
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        out[(m["conjunto"], m["braco"])] = m["metrica"]["score_final"]
    return out


def comparar(base: str, cand: str) -> tuple[bool, list[str]]:
    nb, nc = notas(base), notas(cand)
    linhas, ok = [], True
    for (conj, braco), vb in sorted(nb.items()):
        if braco not in PROTEGIDOS:
            continue
        vc = nc.get((conj, braco))
        if vc is None:
            ok = False
            linhas.append(f"FALTA   {conj:14s} {braco:11s} base {vb:.6f}  (sem medida na candidata)")
        elif vc < vb - TOL:
            ok = False
            linhas.append(f"REGRIDE {conj:14s} {braco:11s} {vb:.6f} -> {vc:.6f}  ({vc - vb:+.6f})")
        elif vc > vb + TOL:
            linhas.append(f"melhora {conj:14s} {braco:11s} {vb:.6f} -> {vc:.6f}  ({vc - vb:+.6f})")
    for (conj, braco), vc in sorted(nc.items()):
        if (conj, braco) not in nb and braco in PROTEGIDOS:
            linhas.append(f"novo    {conj:14s} {braco:11s} {vc:.6f}")
    return ok, linhas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--candidato", required=True)
    a = ap.parse_args()
    ok, linhas = comparar(a.base, a.candidato)
    print("\n".join(linhas) or "(idêntico à base)")
    print("PORTÃO:", "APROVADA" if ok else "REPROVADA")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
