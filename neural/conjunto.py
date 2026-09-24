"""Treino EM CONJUNTO da Laya (empilhamento): ela aprende sobre os candidatos que
o PRÓPRIO conjunto produz, e não sobre spans de gabarito.

Por quê. A Laya é o árbitro final do híbrido: poda o que não é referência e, quando
poda, a arbitragem tenta a próxima borda do grupo (`alternativas`). Treinada só em
spans de gabarito (com borda levemente torta), ela nunca viu os erros típicos dos
membros — regra truncada pela sabotagem, encoder que corta as duas cabeças no mesmo
lugar, união de pedaços — e nem a unanimidade dos três membros num caso difícil.
Aqui ela vê exatamente isso, rotulado pela IoU com o gabarito por construção.

Documentos: gerados pela MESMA fábrica do treino, com OUTRA semente (fora do treino
do detector: os candidatos são os de um detector que não viu o documento).
Cada documento passa por um regime de falha sorteado: nenhuma, regras sabotadas,
membro neural sabotado, ou ambos.

    python -m neural.conjunto candidatos --n 1500 --detector ../artifacts/bracis_detector_v3
    python -m neural.conjunto treinar-laya --base ../artifacts/bracis_laya_v2 \
        --saida ../artifacts/bracis_laya_v3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

DADOS = RAIZ / "dados_bracis" / "neural"
DOCS = DADOS / "conjunto_docs.jsonl"
CANDS = DADOS / "conjunto_candidatos.jsonl"
REGIMES = ("nenhuma", "regras", "neural", "ambos")
FAMILIAS = ("IDENT", "NORMA", "GENER")


def _iou(a0, a1, b0, b1) -> float:
    inter = max(0, min(a1, b1) - max(a0, b0))
    uni = (a1 - a0) + (b1 - b0) - inter
    return inter / uni if uni else 0.0


def rotular(a: int, b: int, spans: list[dict]) -> str:
    """Rótulo do candidato pelo gabarito por construção: a citação que ele casa
    (IoU >= 0,5, a regra da métrica) dá o rótulo dela; senão NAO_REF."""
    melhor, rot = 0.0, "NAO_REF"
    for s in spans:
        v = _iou(a, b, s["inicio"], s["fim"])
        if v > melhor:
            melhor, rot = v, (s["laya"] if s["familia"] in FAMILIAS else "NAO_REF")
    return rot if melhor >= 0.5 else "NAO_REF"


def gerar_candidatos(n: int, semente: int, detector: Path) -> dict:
    from caminhos import banco
    from indice_cabecalho import IndiceCanonico

    from neural import fabrica as F
    from neural.bracos import Hibrido, Neural
    docs = F.gerar_treino(n, semente)
    hib = Hibrido(Neural(IndiceCanonico(banco()).construir(), pasta_det=detector, com_laya=False))
    rng = random.Random(semente + 1)
    linhas, cont = [], Counter()
    t0 = time.time()
    for k, d in enumerate(docs):
        regime = REGIMES[k % len(REGIMES)]
        sab_r = random.Random(rng.random()) if regime in ("regras", "ambos") else None
        sab_n = random.Random(rng.random()) if regime in ("neural", "ambos") else None
        for g in hib.grupos(d["texto"], sab_r, sab_n):
            for pos, c in enumerate([g] + g.get("alternativas", [])):
                rot = rotular(c["inicio"], c["fim"], d["spans"])
                cont[(pos == 0, rot)] += 1
                linhas.append({"doc_id": d["doc_id"], "inicio": c["inicio"], "fim": c["fim"], "rotulo": rot,
                               "regime": regime, "origem": c.get("origem"), "apoio": c.get("apoio", []),
                               "escolhido": pos == 0})
        if (k + 1) % 250 == 0:
            print(f"[conj] {k + 1}/{n} docs, {len(linhas)} candidatos ({time.time() - t0:.0f}s)", flush=True)
    DOCS.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8")
    CANDS.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in linhas) + "\n", encoding="utf-8")
    resumo = {"docs": n, "semente": semente, "detector": str(detector), "candidatos": len(linhas),
              "por_escolhido_rotulo": {f"{'escolhido' if e else 'alternativa'}:{r}": v for (e, r), v in cont.items()}}
    (DADOS / "conjunto_resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    return resumo


def treinar_laya(base: Path, saida: Path, epocas: int, semente: int, replay: float) -> dict:
    """Itens do conjunto + `replay` x essa quantidade de itens do treino padrão da
    Laya (para ela não esquecer os negativos clássicos: prosa, autos, protocolo)."""
    from neural import verificador as V
    rng = random.Random(semente)
    docs = {d["doc_id"]: d for d in (json.loads(l) for l in DOCS.read_text(encoding="utf-8").splitlines()
                                     if l.strip())}
    cands = [json.loads(l) for l in CANDS.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = sorted(docs)
    rng.shuffle(ids)
    dev_ids = set(ids[: max(60, len(ids) // 10)])
    tr, dv = [], []
    for c in cands:
        d = docs[c["doc_id"]]
        (dv if c["doc_id"] in dev_ids else tr).append(
            V.item(d["texto"], c["inicio"], c["fim"], c["rotulo"], {"doc": c["doc_id"], "regime": c["regime"]}))
    padrao = [json.loads(l) for l in (DADOS / "treino_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(padrao)
    rep: list[dict] = []
    for d in padrao:
        if len(rep) >= replay * len(tr):
            break
        rep += V.itens_do_doc(d, rng)
    print(f"[conj] itens: conjunto treino {len(tr)} dev {len(dv)}; replay {len(rep)}; "
          f"rótulos {Counter(x['gold']['label'] for x in tr)}", flush=True)
    return V.treinar_itens(tr + rep, dv, base, saida, epocas, rng=rng,
                           extra={"empilhamento": {"docs": str(DOCS.name), "candidatos": str(CANDS.name),
                                                   "replay": replay, "semente": semente}})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modo", choices=["candidatos", "treinar-laya"])
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--semente", type=int, default=20260928)
    ap.add_argument("--detector", type=Path, default=RAIZ / "artifacts" / "bracis_detector_v3")
    ap.add_argument("--base", type=Path, default=RAIZ / "artifacts" / "bracis_laya_v2")
    ap.add_argument("--saida", type=Path, default=RAIZ / "artifacts" / "bracis_laya_v3")
    ap.add_argument("--epocas", type=int, default=1)
    ap.add_argument("--replay", type=float, default=1.0)
    a = ap.parse_args()
    if a.modo == "candidatos":
        print(json.dumps(gerar_candidatos(a.n, a.semente, a.detector), ensure_ascii=False, indent=1))
    else:
        r = treinar_laya(a.base, a.saida, a.epocas, a.semente, a.replay)
        print(json.dumps({"melhor_macro_f1": r["melhor_macro_f1"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
