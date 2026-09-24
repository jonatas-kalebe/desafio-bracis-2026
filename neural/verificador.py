"""Verificador v2 (Laya): o candidato marcado é COMPLETA, INCOMPLETA ou NAO_REF?

Não decide EXISTÊNCIA — isso é o índice da base. Decide se o trecho é referência
(e se traz identificador). Treinado nas mesmas distribuições do detector, com
negativos difíceis: quase-citações sem âncora (política v2), números
administrativos (autos, protocolo, OAB, fls.), prosa aleatória e bordas tortas.

    python -m neural.verificador treinar --epocas 2
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(RAIZ / "subir_na_4090_laya_b"))

BASE = RAIZ / "artifacts" / "laya_melhor" / "modelo"
SAIDA = RAIZ / "artifacts" / "bracis_laya_v2"
TREINO = RAIZ / "dados_bracis" / "neural" / "treino.jsonl"
JAN = 320
MAX_LEN = 384
ROTULOS = ["COMPLETA", "INCOMPLETA", "NAO_REF"]

INSTR = (
    "O trecho entre [TGT] e [/TGT] é uma referência jurídica (lei, artigo, acórdão, súmula, "
    "tema ou processo)? Em caso afirmativo, ela está COMPLETA (traz os identificadores para "
    "localizá-la) ou INCOMPLETA (falta número, ano, órgão ou artigo)? A EXISTÊNCIA real da "
    "referência não é avaliada aqui — isso é verificado depois na base."
)
CRIT = {
    "COMPLETA": "referência jurídica com identificadores presentes (a verificar na base)",
    "INCOMPLETA": "julgado sem número mas com tribunal, ano e relator; ou artigo sem a lei",
    "NAO_REF": "não é referência: prosa, valor, data, número de autos/protocolo/OAB, "
               "ou menção genérica sem âncora (ex.: reiterados precedentes do tribunal)",
}
PERGUNTA = {"B_VER": {"type": "choice", "instructions": INSTR, "criteria": CRIT}}


def corpo(texto: str, a: int, b: int) -> str:
    return texto[max(0, a - JAN):a] + "[TGT]" + texto[a:b] + "[/TGT]" + texto[b:b + JAN]


_RX_NUM = re.compile(r"(?:[A-Za-zº°.]{0,12}\s*)?\d[\d.\-/]{3,}\d")


def itens_do_doc(d: dict, rng: random.Random) -> list[dict]:
    t, spans = d["texto"], d["spans"]
    saida = []
    for s in spans:
        if s["familia"] == "IGNORAR":          # região sem rótulo (corpus real): nem item, nem negativo
            continue
        a, b = s["inicio"], s["fim"]
        saida.append((a, b, s["laya"]))
        if s["laya"] != "NAO_REF" and rng.random() < 0.3:            # borda torta: mesmo rótulo
            a2 = max(0, a + rng.randint(-6, 4)); b2 = min(len(t), b + rng.randint(-4, 12))
            if b2 - a2 > 3:
                saida.append((a2, b2, s["laya"]))
    ocupado = [(s["inicio"], s["fim"]) for s in spans]
    livres = [m for m in _RX_NUM.finditer(t)
              if not any(m.start() < f and m.end() > i for i, f in ocupado)]
    for m in rng.sample(livres, min(len(livres), 3)):              # números administrativos
        saida.append((m.start(), m.end(), "NAO_REF"))
    palavras = [m for m in re.finditer(r"\S+", t)]
    for _ in range(2):                                             # prosa aleatória
        if len(palavras) > 10:
            i = rng.randrange(len(palavras) - 8)
            a, b = palavras[i].start(), palavras[i + rng.randint(1, 7)].end()
            if not any(a < f and b > ii for ii, f in ocupado):
                saida.append((a, b, "NAO_REF"))
    return [{"state": {"body": corpo(t, a, b)}, "questions": PERGUNTA,
             "gold": {"probabilities": {r: 1.0}, "label": r}, "meta": {"doc": d["doc_id"]}}
            for a, b, r in saida]


def item(texto: str, a: int, b: int, rotulo: str, meta: dict | None = None) -> dict:
    return {"state": {"body": corpo(texto, a, b)}, "questions": PERGUNTA,
            "gold": {"probabilities": {rotulo: 1.0}, "label": rotulo}, "meta": meta or {}}


def treinar(epocas: int = 2, batch: int = 8, grad_accum: int = 2, lr_head=1e-4, lr_enc=1.5e-5,
            n_docs: int | None = None, semente: int = 11) -> dict:
    rng = random.Random(semente)
    docs = [json.loads(l) for l in TREINO.read_text(encoding="utf-8").split("\n") if l.strip()]
    rng.shuffle(docs)
    docs = docs[:n_docs] if n_docs else docs
    n_dev = max(60, len(docs) // 20)
    exs_dev = [x for d in docs[:n_dev] for x in itens_do_doc(d, rng)]
    exs_tr = [x for d in docs[n_dev:] for x in itens_do_doc(d, rng)]
    return treinar_itens(exs_tr, exs_dev, BASE, SAIDA, epocas, batch, grad_accum, lr_head, lr_enc, rng)


def treinar_itens(exs_tr, exs_dev, base: Path, saida: Path, epocas: int = 1, batch: int = 8,
                  grad_accum: int = 2, lr_head=1e-4, lr_enc=1.5e-5, rng=None, extra: dict | None = None) -> dict:
    """Ajuste fino da Laya a partir de `base` (modelo da laya_b) em itens prontos."""
    import torch
    from laya_b import treinar_laya as TL
    rng = rng or random.Random(11)
    BASE, SAIDA = base, saida  # noqa: N806  (nomes do laço abaixo)
    ctx = TL.carregar_agente(BASE)
    ctx["max_len"] = MAX_LEN
    t0 = time.time()
    it_tr = TL.preparar_itens(ctx, exs_tr)
    it_dev = TL.preparar_itens(ctx, exs_dev)
    print(f"[ver] itens treino {len(it_tr)} dev {len(it_dev)} ({time.time() - t0:.0f}s)", flush=True)
    model = ctx["model"]
    for p in model.encoder.embeddings.parameters():
        p.requires_grad_(False)
    if hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()
    enc_ids = {id(p) for p in model.encoder.parameters()}
    opt = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": lr_head},
         {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr_enc}],
        weight_decay=0.01)
    print("[ver] dev antes:", TL.avaliar_dev_multi(model, it_dev, ctx), flush=True)
    melhor, hist = -1.0, []
    for ep in range(epocas):
        rng.shuffle(it_tr)
        r = TL.treinar_epoca(model, it_tr, opt, ctx, batch=batch, grad_accum=grad_accum, log_cada=500)
        dv = TL.avaliar_dev_multi(model, it_dev, ctx)
        hist.append({"epoca": ep, **r, "dev": dv})
        print(f"[ver] época {ep}: {r} dev {dv}", flush=True)
        if dv["macro_f1"] > melhor:
            melhor = dv["macro_f1"]
            TL.salvar(model, BASE, SAIDA, ctx["tok"])
            (SAIDA / "treino_bracis.json").write_text(
                json.dumps({"base": str(BASE), "max_len": MAX_LEN, "hist": hist, "instr": INSTR, "crit": CRIT,
                            "n_treino": len(exs_tr), "n_dev": len(exs_dev), **(extra or {})},
                           ensure_ascii=False, indent=1), encoding="utf-8")
    return {"melhor_macro_f1": melhor, "hist": hist}


class Verificador:
    """Inferência em lote: probs {COMPLETA, INCOMPLETA, NAO_REF} por candidato."""

    def __init__(self, pasta: Path = SAIDA):
        import torch
        from laya_b import treinar_laya as TL
        self.TL, self.torch = TL, torch
        self.ctx = TL.carregar_agente(pasta)
        self.ctx["max_len"] = MAX_LEN
        self.ctx["model"].eval()

    def probs(self, texto: str, cands: list[tuple[int, int]], batch: int = 16) -> list[dict]:
        if not cands:
            return []
        TL, torch, ctx = self.TL, self.torch, self.ctx
        exs = [{"state": {"body": corpo(texto, a, b)}, "questions": PERGUNTA,
                "gold": {"probabilities": {"COMPLETA": 1.0}}} for a, b in cands]
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            itens = TL.preparar_itens(ctx, exs)
        out = []
        with torch.no_grad():
            for i in range(0, len(itens), batch):
                lote = itens[i:i + batch]
                b = TL._collate(lote, ctx["pad_id"], ctx["dev"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = ctx["model"](b["input_ids"], b["attention_mask"], b["marker_pos"],
                                         b["marker_mask"], b["qtype"])
                pr = torch.softmax(lg.float().masked_fill(~b["marker_mask"].bool(), -1e4), -1).cpu()
                for it, p in zip(lote, pr):
                    out.append({lab: float(p[j]) for j, lab in enumerate(it["labels"])})
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["treinar"])
    ap.add_argument("--epocas", type=int, default=2)
    ap.add_argument("--n-docs", type=int, default=None)
    a = ap.parse_args()
    r = treinar(a.epocas, n_docs=a.n_docs)
    print(json.dumps({"melhor_macro_f1": r["melhor_macro_f1"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
