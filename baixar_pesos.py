"""Baixa os pesos da solução do Hugging Face, na revisão FIXA do manifesto.

    python baixar_pesos.py                 # -> ./artifacts (ou $BRACIS_ARTEFATOS)
    python baixar_pesos.py --destino <dir>

O repositório e a revisão (hash de commit do Hugging Face) estão em
`neural/PESOS.json`. Cada arquivo é conferido pelo sha256 do manifesto; um
arquivo que não bate faz o script falhar. É o único passo que usa internet: a
execução (`run.sh`) roda offline. No Docker, este script roda no `docker build`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
MANIFESTO = AQUI / "neural" / "PESOS.json"


def sha256(arq: Path) -> str:
    h = hashlib.sha256()
    with arq.open("rb") as fh:
        for bloco in iter(lambda: fh.read(1 << 24), b""):
            h.update(bloco)
    return h.hexdigest()


def conferir(destino: Path, pesos: list[dict]) -> list[str]:
    """Caminhos (relativos ao destino) ausentes ou com sha256 diferente."""
    ruins = []
    for p in pesos:
        rel = Path(p["caminho"]).relative_to("artifacts")
        arq = destino / rel
        if not arq.is_file() or arq.stat().st_size != p["bytes"] or sha256(arq) != p["sha256"]:
            ruins.append(rel.as_posix())
    return ruins


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    padrao = os.environ.get("BRACIS_ARTEFATOS") or str(AQUI / "artifacts")
    ap.add_argument("--destino", type=Path, default=Path(padrao))
    args = ap.parse_args()

    man = json.loads(MANIFESTO.read_text(encoding="utf-8-sig"))
    destino = args.destino.resolve()
    faltam = conferir(destino, man["pesos"])
    if not faltam:
        print(f"pesos já presentes e conferidos em {destino}")
        return 0
    from huggingface_hub import hf_hub_download
    print(f"baixando {len(faltam)} arquivo(s) de {man['hf_repo']} @ {man['hf_revisao']} -> {destino}")
    for rel in faltam:
        hf_hub_download(repo_id=man["hf_repo"], filename=rel, revision=man["hf_revisao"],
                        local_dir=str(destino))
        print(f"  ok {rel}")
    ruins = conferir(destino, man["pesos"])
    if ruins:
        print(f"ERRO: sha256 diferente do manifesto: {ruins}", file=sys.stderr)
        return 1
    print(f"pesos conferidos (sha256) em {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
