"""Detector v2: encoder mmBERT-BRLegal + 2 cabeças BIO em 3 famílias (IDENT/NORMA/GENER).

* Cabeça B (descoberta): NÃO vê as regras. É o braço neural puro.
* Cabeça A (refinadora): vê as marcas das regras (`mark_emb`) e aprende a CONSERTAR
  a borda delas. No treino as marcas vêm das regras reais rodando sobre o texto
  perturbado — que já falham sozinhas no extremo — e ainda são SABOTADAS
  (cortadas, estendidas, apagadas, marcadas em distrator).

    python -m neural.detector treinar --passos 6000
    python -m neural.detector smoke   # 1 doc do treino, decodificado
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

#: Pasta dos pesos: `BRACIS_ARTEFATOS` ou `<raiz>/artifacts` (no repositório
#: standalone, `<repo>/artifacts`, preenchida por `baixar_pesos.py`).
ARTEFATOS = Path(os.environ["BRACIS_ARTEFATOS"]) if os.environ.get("BRACIS_ARTEFATOS") else RAIZ / "artifacts"
BASE = ARTEFATOS / "v1_campeao"            # encoder DAPT (dentro do modelo.pt) + tokenizer
SAIDA = ARTEFATOS / "bracis_detector_v2"
#: GPU quando houver (a avaliação oficial tem); CPU só para teste de fumaça.
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TREINO = RAIZ / "dados_bracis" / "neural" / "treino.jsonl"

FAMILIAS = ["IDENT", "NORMA", "GENER"]
TAGS = ["O"] + [f"{p}-{f}" for f in FAMILIAS for p in ("B", "I")]
T2I = {t: i for i, t in enumerate(TAGS)}


class Detector(nn.Module):
    def __init__(self, encoder_dir: Path, dropout: float = 0.1):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.enc = AutoModel.from_config(AutoConfig.from_pretrained(str(encoder_dir)))
        h = self.enc.config.hidden_size
        self.mark_emb = nn.Embedding(2, h)
        nn.init.zeros_(self.mark_emb.weight)
        self.drop = nn.Dropout(dropout)
        self.headA = nn.Linear(h, len(TAGS))
        self.headB = nn.Linear(h, len(TAGS))

    def forward(self, ids, att, mark):
        h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        return self.headA(self.drop(h + self.mark_emb(mark))), self.headB(self.drop(h))


def carregar_base() -> tuple[Detector, object]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BASE / "encoder"))
    m = Detector(BASE / "encoder")
    sd = torch.load(BASE / "modelo.pt", map_location="cpu", weights_only=False)["state_dict"]
    sd = {k: v for k, v in sd.items() if k.startswith(("enc.", "mark_emb."))}
    faltando = m.load_state_dict(sd, strict=False)
    assert not [k for k in faltando.missing_keys if k.startswith("enc.")], faltando.missing_keys[:5]
    return m, tok


def carregar(pasta: Path = SAIDA) -> tuple[Detector, object, dict]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BASE / "encoder"))
    m = Detector(BASE / "encoder")
    m.load_state_dict(torch.load(pasta / "detector.pt", map_location="cpu", weights_only=False))
    cfg = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    return m, tok, cfg


# ------------------------------------------------------------------ rótulos e janelas

def rotulos_por_token(offsets, spans, so_positivos: bool = False) -> list[int]:
    """BIO por token. Spans `IGNORAR` (janelas reais do corpus: trecho que a regra
    marca e o anotador não) ficam SEM rótulo (-100): nem positivo, nem O.

    `so_positivos` (janelas do corpus): fora dos spans anotados, TUDO fica sem
    rótulo. O corpus ensina como é uma citação real quebrada; não ensina o que é O,
    porque ali relator/órgão/tribunal ficam fora da citação e isso contradiz a
    GENER do desafio (`precedente do STJ de 2017, relatoria do Ministro X`) — o
    detector v4 treinado com O no corpus cortou e perdeu GENER (c14 reprovada)."""
    lab = [-100 if so_positivos else 0] * len(offsets)
    for s in spans:
        if s["familia"] == "IGNORAR":
            for i, (a, b) in enumerate(offsets):
                if b > s["inicio"] and a < s["fim"] and b > a:
                    lab[i] = -100
            continue
        if s["familia"] not in FAMILIAS:
            continue
        primeiro = True
        for i, (a, b) in enumerate(offsets):
            if b > s["inicio"] and a < s["fim"] and b > a:
                lab[i] = T2I[("B-" if primeiro else "I-") + s["familia"]]
                primeiro = False
    return lab


def marcas_por_token(offsets, marcas) -> list[int]:
    return [1 if any(b > m0 and a < m1 for m0, m1 in marcas) else 0 for a, b in offsets]


def sabotar(marcas: list[tuple[int, int]], texto: str, rng: random.Random) -> list[tuple[int, int]]:
    """Falhas de regra simuladas: apagar, cortar, estender, marcar distrator."""
    out = []
    for a, b in marcas:
        r = rng.random()
        if r < 0.15:
            continue                                   # regra não viu
        if r < 0.35:
            corte = rng.randint(1, max(1, (b - a) // 2))
            a, b = (a + corte, b) if rng.random() < 0.5 else (a, b - corte)
        elif r < 0.45:
            a, b = max(0, a - rng.randint(1, 25)), min(len(texto), b + rng.randint(1, 40))
        if b > a:
            out.append((a, b))
    for _ in range(rng.choice([0, 0, 1, 2])):            # marca espúria
        a = rng.randrange(0, max(1, len(texto) - 20))
        out.append((a, a + rng.randint(5, 20)))
    return out


def marcas_de_regras(texto: str) -> list[tuple[int, int]]:
    from extrair import extrair
    return [(s.inicio, s.fim) for s in extrair(texto)]


def janelas_doc(tok, texto, spans, marcas, max_len=256, stride=64, so_positivos: bool = False):
    enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    lab = rotulos_por_token(offs, spans, so_positivos) if spans is not None else None
    mk = marcas_por_token(offs, marcas)
    n = max_len - 2
    passo = n - stride
    saida = []
    ini = 0
    while True:
        fim = min(len(ids), ini + n)
        item = {"ids": [tok.cls_token_id] + ids[ini:fim] + [tok.sep_token_id],
                "mark": [0] + mk[ini:fim] + [0], "offs": offs[ini:fim], "ini": ini}
        if lab is not None:
            item["lab"] = [-100] + lab[ini:fim] + [-100]
        saida.append(item)
        if fim >= len(ids):
            break
        ini += passo
    return saida


# ------------------------------------------------------------------ treino

def _lote(itens, pad, dev):
    L = max(len(x["ids"]) for x in itens)
    n = len(itens)
    ids = torch.full((n, L), pad, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    mk = torch.zeros((n, L), dtype=torch.long)
    lab = torch.full((n, L), -100, dtype=torch.long)
    for i, x in enumerate(itens):
        k = len(x["ids"])
        ids[i, :k] = torch.tensor(x["ids"])
        att[i, :k] = 1
        mk[i, :k] = torch.tensor(x["mark"])
        if "lab" in x:
            lab[i, :k] = torch.tensor(x["lab"])
    return ids.to(dev), att.to(dev), mk.to(dev), lab.to(dev)


def construir_exemplos(docs, tok, rng, max_len=256, stride=64):
    exs = []
    for d in docs:
        marcas = sabotar(marcas_de_regras(d["texto"]), d["texto"], rng)
        for j in janelas_doc(tok, d["texto"], d["spans"], marcas, max_len, stride,
                             so_positivos=d.get("so_positivos", False)):
            positivo = any(t > 0 for t in j["lab"] if t != -100)
            if positivo or rng.random() < 0.35:        # janelas só-O: amostradas
                exs.append(j)
    return exs


def treinar(passos: int, batch: int = 4, lr_enc: float = 3e-5, lr_head: float = 3e-4,
            wO: float = 0.5, semente: int = 7, max_len: int = 256,
            treino: Path = TREINO, saida: Path = SAIDA, init: Path | None = None) -> dict:
    """`init`: AJUSTE FINO a partir de um detector já treinado (v4: partir do v3,
    que está perfeito na fase 1; treinar do zero mexe em bordas por sorteio)."""
    dev = "cuda"
    rng = random.Random(semente)
    docs = [json.loads(l) for l in treino.read_text(encoding="utf-8").split("\n") if l.strip()]
    rng.shuffle(docs)
    n_dev = max(50, len(docs) // 20)
    dev_docs, tr_docs = docs[:n_dev], docs[n_dev:]
    dev_docs = [d for d in dev_docs if not d.get("so_positivos")]   # sem O de gabarito
    m, tok = (carregar(init)[:2] if init else carregar_base())
    t0 = time.time()
    exs = construir_exemplos(tr_docs, tok, rng, max_len)
    print(f"[det] {len(exs)} janelas de treino em {time.time() - t0:.0f}s", flush=True)
    for p in m.enc.embeddings.parameters():
        p.requires_grad_(False)
    m.enc.gradient_checkpointing_enable()
    m.to(dev)
    w = torch.tensor([wO] + [1.0] * (len(TAGS) - 1), device=dev)
    enc_ids = {id(p) for p in m.enc.parameters()}
    opt = torch.optim.AdamW([
        {"params": [p for p in m.parameters() if p.requires_grad and id(p) not in enc_ids], "lr": lr_head},
        {"params": [p for p in m.enc.parameters() if p.requires_grad], "lr": lr_enc}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_head, lr_enc], total_steps=passos,
                                                pct_start=0.06, anneal_strategy="linear")
    pad = tok.pad_token_id or 0
    m.train()
    t0 = time.time()
    melhor = -1.0
    for passo in range(1, passos + 1):
        lote = [exs[rng.randrange(len(exs))] for _ in range(batch)]
        ids, att, mk, lab = _lote(lote, pad, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            la, lb = m(ids, att, mk)
        perda = sum(_ce_borda(lg, lab, w) for lg in (la, lb))
        perda.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        if passo % 200 == 0:
            print(f"[det] passo {passo}/{passos} perda {float(perda):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if passo % 1500 == 0 or passo == passos:
            r = avaliar_docs(m, tok, dev_docs[:120], max_len=max_len)
            print(f"[det] dev passo {passo}: {r}", flush=True)
            if r["B"]["f1"] + r["A"]["f1"] > melhor:
                melhor = r["B"]["f1"] + r["A"]["f1"]
                salvar(m, {"passo": passo, "dev": r, "max_len": max_len, "stride": 64, "tags": TAGS,
                           "treino": treino.name, "passos": passos, "semente": semente}, saida)
            m.train()
    return {"melhor_soma_f1": melhor, "segundos": round(time.time() - t0)}


def _ce_borda(logits, lab, w):
    """CE com ênfase 3x nos tokens O vizinhos de um span (borda)."""
    per = F.cross_entropy(logits.float().transpose(1, 2), lab, weight=w, ignore_index=-100, reduction="none")
    pos = (lab > 0).float().unsqueeze(1)
    perto = F.max_pool1d(pos, 5, 1, 2).squeeze(1) > 0
    enf = torch.where((lab == 0) & perto, 3.0, 1.0)
    return (per * enf).sum() / (lab != -100).sum().clamp_min(1)


def salvar(m, cfg, saida: Path = SAIDA):
    saida.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), saida / "detector.pt")
    (saida / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ inferência

@torch.no_grad()
def prever(m, tok, texto: str, marcas=None, *, cabeca="B", max_len=256, stride=64,
           dev=DEV, batch=16) -> list[dict]:
    """Spans por caractere: [{inicio, fim, familia, score}] — média das janelas sobrepostas."""
    js = janelas_doc(tok, texto, None, marcas or [], max_len, stride)
    enc_len = js[-1]["ini"] + len(js[-1]["offs"])
    soma = torch.zeros((enc_len, len(TAGS)))
    cont = torch.zeros((enc_len, 1))
    m.eval()
    pad = tok.pad_token_id or 0
    for i in range(0, len(js), batch):
        lote = js[i:i + batch]
        ids, att, mk, _ = _lote(lote, pad, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            la, lb = m(ids, att, mk)
        pr = torch.softmax((la if cabeca == "A" else lb).float(), -1).cpu()
        for j, x in enumerate(lote):
            k = len(x["offs"])
            soma[x["ini"]:x["ini"] + k] += pr[j, 1:k + 1]
            cont[x["ini"]:x["ini"] + k] += 1
    prob = soma / cont.clamp_min(1)
    offs = [o for x in js for o in x["offs"]]
    offs_tok = {}
    for x in js:
        for k, o in enumerate(x["offs"]):
            offs_tok[x["ini"] + k] = o
    tags = prob.argmax(-1).tolist()
    spans, i = [], 0
    while i < enc_len:
        t = TAGS[tags[i]]
        if t.startswith("B-") or (t.startswith("I-") and (i == 0 or TAGS[tags[i - 1]] == "O")):
            fam = t[2:]
            j = i + 1
            while j < enc_len and TAGS[tags[j]] == f"I-{fam}":
                j += 1
            a, b = offs_tok[i][0], offs_tok[j - 1][1]
            while a < b and texto[a].isspace():
                a += 1
            while b > a and texto[b - 1] in " \n\t.,;:":
                b -= 1
            score = float(prob[i:j, 1:].sum(-1).mean())
            if b > a:
                spans.append({"inicio": a, "fim": b, "familia": fam, "score": score})
            i = j
        else:
            i += 1
    return spans


def avaliar_docs(m, tok, docs, max_len=256) -> dict:
    """P/R/F1 de span (IoU >= 0,5, família certa) para as duas cabeças."""
    res = {}
    for cab in ("A", "B"):
        tp = fp = fn = 0
        for d in docs:
            gold = [s for s in d["spans"] if s["familia"] in FAMILIAS]
            marcas = marcas_de_regras(d["texto"]) if cab == "A" else []
            pred = prever(m, tok, d["texto"], marcas, cabeca=cab, max_len=max_len)
            usados = set()
            for p in pred:
                ok = None
                for gi, g in enumerate(gold):
                    if gi in usados or g["familia"] != p["familia"]:
                        continue
                    inter = max(0, min(p["fim"], g["fim"]) - max(p["inicio"], g["inicio"]))
                    uni = (p["fim"] - p["inicio"]) + (g["fim"] - g["inicio"]) - inter
                    if uni and inter / uni >= 0.5:
                        ok = gi
                        break
                if ok is None:
                    fp += 1
                else:
                    usados.add(ok); tp += 1
            fn += len(gold) - len(usados)
        p_ = tp / max(1, tp + fp); r_ = tp / max(1, tp + fn)
        res[cab] = {"p": round(p_, 4), "r": round(r_, 4), "f1": round(2 * p_ * r_ / max(1e-9, p_ + r_), 4)}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["treinar", "smoke"])
    ap.add_argument("--passos", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--treino", type=Path, default=TREINO)
    ap.add_argument("--saida", type=Path, default=SAIDA)
    ap.add_argument("--init", type=Path, default=None, help="ajuste fino a partir deste detector")
    ap.add_argument("--lr-enc", type=float, default=3e-5)
    ap.add_argument("--lr-head", type=float, default=3e-4)
    a = ap.parse_args()
    if a.modo == "treinar":
        print(json.dumps(treinar(a.passos, a.batch, lr_enc=a.lr_enc, lr_head=a.lr_head, treino=a.treino,
                                 saida=a.saida, init=a.init), ensure_ascii=False), flush=True)
        return 0
    m, tok = carregar_base()
    d = json.loads(TREINO.read_text(encoding="utf-8").split("\n")[0])
    exs = construir_exemplos([d], tok, random.Random(0))
    print(len(exs), "janelas; tags na 1ª:", sorted(set(TAGS[t] for t in exs[0]["lab"] if t >= 0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
