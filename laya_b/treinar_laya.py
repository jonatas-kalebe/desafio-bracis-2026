"""Treino NATIVO da Laya no transformer B (choice VALID/INVALID) — I/O idêntica à da Laya.

Peças reusáveis (a campanha B usa todas):
  carregar_agente(ckpt) -> ctx (agent, tok, model, dev, max_len, head_max_len, pad_id)
  preparar_itens(ctx, exs) -> itens (ids, markers, qtype, target, label, pos_valid, y)
  treinar_epoca(model, itens, opt, ctx, ...) ; avaliar_dev(model, itens, ctx) -> {acc, auroc}
  salvar(model, base_ckpt, out_ckpt, tok)

Forward/loss = notebook oficial: model(input_ids, attention_mask, marker_pos, marker_mask, qtype)
-> (logits, act); loss = GRPO(proper_reward) + cross-entropy soft.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import config


def _champion_ou_laya() -> Path:
    ap = config.CHECKPOINTS / "champion" / "aponta_para.txt"
    if ap.exists():
        p = Path(ap.read_text(encoding="utf-8").strip())
        if p.exists():
            return p
    return config.LAYA_DIR


def _extrair_seq(seq):
    if isinstance(seq, dict):
        return (seq.get("ids") or seq.get("input_ids"),
                seq.get("markers") or seq.get("marker_pos"), seq.get("qtype", seq.get("type", 0)))
    if isinstance(seq, (list, tuple)):
        return seq[0], seq[1], (seq[2] if len(seq) > 2 else 0)
    return getattr(seq, "ids", None), getattr(seq, "markers", None), getattr(seq, "qtype", 0)


def carregar_exemplos(caminho: Path, n: int | None = None) -> list[dict]:
    exs = []
    for ln in Path(caminho).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            exs.append(json.loads(ln))
            if n and len(exs) >= n:
                break
    return exs


def carregar_agente(base_ckpt: Path):
    import torch
    import laya
    agent = laya.load(str(base_ckpt))
    dev = getattr(agent, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = getattr(agent, "cfg", {}) or {}
    tok = agent.tok
    return {"agent": agent, "tok": tok, "model": agent.model.to(dev), "dev": dev,
            "max_len": int(cfg.get("max_len", 1024)), "head_max_len": int(cfg.get("head_max_len", 256)),
            "pad_id": tok.pad_token_id if tok.pad_token_id is not None else 0}


def preparar_itens(ctx, exs: list[dict]) -> list[dict]:
    from laya.common import build_sequence, render_options
    agent, tok = ctx["agent"], ctx["tok"]
    itens = []
    for i, ex in enumerate(exs):
        state = ex["state"]
        qkind, q = next(iter(ex["questions"].items()))
        qi = agent._to_internal(q)
        labels = [o.split(":", 1)[0].strip() for o in render_options(qi)]
        ids, markers, qtype = _extrair_seq(
            build_sequence(tok, state, qi, max_len=ctx["max_len"], head_max_len=ctx["head_max_len"]))
        probs = ex["gold"].get("probabilities", {})
        target = [float(probs.get(lab, 0.0)) for lab in labels]
        s = sum(target) or 1.0
        target = [t / s for t in target]
        pos_valid = labels.index("VALID") if "VALID" in labels else 0
        label = int(max(range(len(target)), key=lambda j: target[j]))
        itens.append({"ids": list(ids), "markers": list(markers), "qtype": int(qtype),
                      "target": target, "label": label, "pos_valid": pos_valid,
                      "y": int(label == pos_valid), "qkind": qkind, "labels": labels,
                      "meta": ex.get("meta", {})})
        if i == 0:
            print(f"[treino-B] SEQ n_ids={len(ids)} n_markers={len(markers)} qtype={qtype} "
                  f"labels={labels} target={target}", flush=True)
    return itens


def _collate(lote, pad_id, dev):
    import torch
    n = len(lote); L = max(len(it["ids"]) for it in lote); K = max(len(it["markers"]) for it in lote)
    ids = torch.full((n, L), pad_id, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    mpos = torch.zeros((n, K), dtype=torch.long); mmask = torch.zeros((n, K), dtype=torch.bool)
    target = torch.zeros((n, K), dtype=torch.float); qtype = torch.zeros(n, dtype=torch.long)
    for i, it in enumerate(lote):
        idl = it["ids"]; ids[i, :len(idl)] = torch.tensor(idl, dtype=torch.long); att[i, :len(idl)] = 1
        for j, m in enumerate(it["markers"][:K]):
            mpos[i, j] = int(m); mmask[i, j] = True
        for j, t in enumerate(it["target"][:K]):
            target[i, j] = t
        qtype[i] = it["qtype"]
    return {"input_ids": ids.to(dev), "attention_mask": att.to(dev), "marker_pos": mpos.to(dev),
            "marker_mask": mmask.to(dev), "target": target.to(dev), "qtype": qtype.to(dev)}


def _loss_grpo_ce(logits, target, qtype, mask, proper_reward, sigma, group):
    import torch
    k = mask.sum(-1, keepdim=True).clamp(min=1)
    eps = torch.randn((group,) + logits.shape, device=logits.device) * sigma * mask
    eps = (eps - eps.sum(-1, keepdim=True) / k) * mask
    z = logits.detach().unsqueeze(0) + eps
    q = torch.softmax(z.masked_fill(~mask, -1e4), -1)
    r = proper_reward(q, target.unsqueeze(0), qtype, mask, w_sph=0.75, w_rps=1.0)
    adv = r - r.mean(0, keepdim=True); adv = adv / (adv.std() + 1e-6)
    logp = -(((z - logits.unsqueeze(0)) ** 2) * mask).sum(-1) / (2 * sigma ** 2)
    loss_rl = -(adv * logp).mean()
    loss_ce = -(target * torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)).sum(-1).mean()
    return loss_rl + loss_ce


def treinar_epoca(model, itens, opt, ctx, *, batch=8, grad_accum=4, sigma=0.5, group=8, log_cada=100):
    import torch
    from laya.common import proper_reward
    import time
    model.train(); dev, pad_id = ctx["dev"], ctx["pad_id"]
    amp = str(dev).startswith("cuda")
    dt = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    opt.zero_grad(); t0 = time.time(); soma = 0.0; passos = 0
    for bi in range(0, len(itens), batch):
        b = _collate(itens[bi:bi + batch], pad_id, dev)
        with torch.autocast("cuda", dtype=dt, enabled=amp):
            logits, _ = model(b["input_ids"], b["attention_mask"], b["marker_pos"],
                              b["marker_mask"], b["qtype"])
        mask = b["marker_mask"].bool()
        loss = _loss_grpo_ce(logits.float(), b["target"], b["qtype"], mask, proper_reward, sigma, group)
        (loss / grad_accum).backward()
        if (passos + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
        soma += float(loss); passos += 1
        if passos % log_cada == 0:
            print(f"    [treino-B] passo {passos}/{(len(itens)+batch-1)//batch} loss {float(loss):.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return {"loss_media": round(soma / max(passos, 1), 4), "segundos": round(time.time() - t0, 1)}


def avaliar_dev(model, itens, ctx, batch=16):
    import torch
    from . import metrics
    model.eval(); dev, pad_id = ctx["dev"], ctx["pad_id"]
    amp = str(dev).startswith("cuda")
    dt = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    pv, y = [], []
    with torch.no_grad():
        for bi in range(0, len(itens), batch):
            lote = itens[bi:bi + batch]
            b = _collate(lote, pad_id, dev)
            with torch.autocast("cuda", dtype=dt, enabled=amp):
                logits, _ = model(b["input_ids"], b["attention_mask"], b["marker_pos"],
                                  b["marker_mask"], b["qtype"])
            prob = torch.softmax(logits.float().masked_fill(~b["marker_mask"].bool(), -1e4), -1)
            for it, pr in zip(lote, prob):
                pv.append(float(pr[it["pos_valid"]])); y.append(it["y"])
    model.train()
    pred = [1 if p >= 0.5 else 0 for p in pv]
    acc = sum(int(a == b_) for a, b_ in zip(pred, y)) / len(y) if y else float("nan")
    return {"acc": round(acc, 4), "auroc": metrics.auroc(pv, y), "n": len(y)}


def avaliar_dev_multi(model, itens, ctx, batch=16):
    """Dev multi-classe (B_CLASSE real/incompleta/inventada/nao_ref): acc + macro-F1 + F1 por classe.
    Predição = argmax dos marcadores de opção. Também reporta AUROC de P(alucinação) = 1-P(REAL)."""
    import torch
    from . import metrics
    model.eval(); dev, pad_id = ctx["dev"], ctx["pad_id"]
    amp = str(dev).startswith("cuda")
    dt = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    pred, gold, p_ref, y_ref = [], [], [], []
    with torch.no_grad():
        for bi in range(0, len(itens), batch):
            lote = itens[bi:bi + batch]
            b = _collate(lote, pad_id, dev)
            with torch.autocast("cuda", dtype=dt, enabled=amp):
                logits, _ = model(b["input_ids"], b["attention_mask"], b["marker_pos"],
                                  b["marker_mask"], b["qtype"])
            prob = torch.softmax(logits.float().masked_fill(~b["marker_mask"].bool(), -1e4), -1)
            for it, pr in zip(lote, prob):
                labs = it["labels"]; k = len(labs)
                j = int(pr[:k].argmax())
                pred.append(labs[j]); gold.append(labs[it["label"]])
                if "NAO_REF" in labs:                     # eixo auxiliar: é-referência vs não
                    inr = labs.index("NAO_REF")
                    p_ref.append(1.0 - float(pr[inr])); y_ref.append(int(it["label"] != inr))
    model.train()
    presentes = sorted(set(gold) | set(pred))             # deriva as classes DO DADO (3 ou 4)
    f1c = {c: metrics.macro_f1([p == c for p in pred], [g == c for g in gold], [True]) for c in presentes}
    return {"n": len(gold), "acc": metrics.accuracy(pred, gold),
            "macro_f1": metrics.macro_f1(pred, gold, presentes),
            "f1_por_classe": {c: round(v, 4) for c, v in f1c.items()},
            "auroc_ref": metrics.auroc(p_ref, y_ref)}


def salvar(model, base_ckpt: Path, out_ckpt: Path, tok=None):
    from safetensors.torch import save_file
    out_ckpt.mkdir(parents=True, exist_ok=True)
    for p in base_ckpt.rglob("*"):
        if any(x in p.parts for x in (".git", ".cache")):
            continue
        alvo = out_ckpt / p.relative_to(base_ckpt)
        if p.is_dir():
            alvo.mkdir(parents=True, exist_ok=True)
        elif p.name != "model.safetensors":
            alvo.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, alvo)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(out_ckpt / "model.safetensors"))
    print(f"[treino-B] salvo em {out_ckpt}", flush=True)


def treinar(silver: Path, base_ckpt: Path, out_ckpt: Path, *, n=None, epochs=1, batch=8,
            grad_accum=4, lr_head=1e-4, lr_enc=1e-5) -> dict:
    import torch
    ctx = carregar_agente(base_ckpt)
    itens = preparar_itens(ctx, carregar_exemplos(silver, n))
    print(f"[treino-B] {len(itens)} exemplos | base={base_ckpt.name} dev={ctx['dev']}", flush=True)
    model = ctx["model"]
    enc_ids = {id(p) for p in model.encoder.parameters()}
    opt = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": lr_head},
         {"params": list(model.encoder.parameters()), "lr": lr_enc}], weight_decay=0.01)
    for ep in range(epochs):
        r = treinar_epoca(model, itens, opt, ctx, batch=batch, grad_accum=grad_accum)
        print(f"[treino-B] época {ep}: {r}", flush=True)
    salvar(model, base_ckpt, out_ckpt, ctx["tok"])
    return {"exemplos": len(itens), "checkpoint": str(out_ckpt)}
