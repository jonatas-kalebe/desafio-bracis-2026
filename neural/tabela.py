"""Tabela conjunto × braço de uma rodada de medidas (markdown).

    python -m neural.tabela --rotulo r11 > dados_bracis/neural/medidas/r11_tabela.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

from neural.avaliar import CONJUNTOS, MEDIDAS  # noqa: E402

ORDEM = ["regras", "regras_sab", "neural", "cabeca_a", "neural_sab", "hibrido", "sabotado", "sab_neural",
         "sab_ambos"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotulo", required=True)
    a = ap.parse_args()
    notas: dict[tuple[str, str], float] = {}
    for p in MEDIDAS.glob(f"{a.rotulo}_*.json"):
        m = json.loads(p.read_text(encoding="utf-8"))
        notas[(m["conjunto"], m["braco"])] = m["metrica"]["score_final"]
    bracos = [b for b in ORDEM if any(k[1] == b for k in notas)]
    conjs = [c for c in CONJUNTOS if any(k[0] == c for k in notas)]
    print("| conjunto | " + " | ".join(bracos) + " |")
    print("|---|" + "---:|" * len(bracos))
    for c in conjs:
        cel = []
        for b in bracos:
            v = notas.get((c, b))
            cel.append("—" if v is None else (f"**{v:.5f}**" if v >= 1.0998 else f"{v:.5f}"))
        print(f"| {c} | " + " | ".join(cel) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
