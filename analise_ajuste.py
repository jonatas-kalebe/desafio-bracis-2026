"""Onde o transformer alinhado fica em relacao ao GPT -- na metade AJUSTE.

Compara tres sistemas sobre exatamente as mesmas 96 citacoes: o LLM isolado
(sem repositorio), o extrator de regras, e o transformer com o alinhamento de
decodificacao. E calcula o **teto aritmetico**: quanto da diferenca e
alcancavel sem resolver a classe `incompleta`.
"""
import collections, json, sys
from pathlib import Path
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "solucao")); sys.path.insert(0, str(AQUI.parent))
from gabarito import carregar, texto_do_documento
from particao import documentos_da_parte
from solucao.avaliar_transformer import iou, medir, prever
from tagger.modelo.treinar import MODELOS

AJUSTE = documentos_da_parte("ajuste")
ouro = [c for c in carregar() if c.documento_id in AJUSTE]
por_classe = collections.Counter(c.classificacao for c in ouro)
print(f"metade AJUSTE: {len(AJUSTE)} acordaos, {len(ouro)} citacoes")
print("  por classificacao:", dict(por_classe))

# --- LLM isolado, mesma metade -------------------------------------------
def _norm(s): return " ".join(s.split())
llm = {}
for linha in (AQUI / "baseline_llm/saida_isolada.jsonl").read_text(
        encoding="utf-8").split("\n"):
    if not linha.strip(): continue
    d = json.loads(linha)
    llm[d["documento_id"]] = [_norm(c["trecho"]) for c in d.get("citacoes", [])]

achou_llm = collections.Counter(); total = collections.Counter()
for c in ouro:
    total[c.classificacao] += 1; total["TOTAL"] += 1
    alvo = _norm(c.trecho)
    if any(alvo in p or p in alvo for p in llm.get(c.documento_id, [])):
        achou_llm[c.classificacao] += 1; achou_llm["TOTAL"] += 1

# --- transformer alinhado -------------------------------------------------
CK = "legal-bert-ptbr__r1_v1_tamanho_de_controle"
prev = prever(MODELOS / CK)
passos = ["costurar", "origem", "rubrica", "artigo"]
r = medir(prev, passos=passos, parte="ajuste")
rt = r["recall"]

print(f"\n{'sistema':34} {'TOTAL':>7} {'incompleta':>11} {'inventada':>10} {'real':>7}")
def linha(nome, d, tot):
    f = lambda k: (d[k] / tot[k]) if tot.get(k) else 0.0
    print(f"  {nome:32} {f('TOTAL'):7.4f} {f('incompleta'):11.4f} "
          f"{f('inventada'):10.4f} {f('real'):7.4f}")
linha("LLM isolado (gemini/gpt)", achou_llm, total)

tt = {k: sum(v["de"] for kk, v in rt.items() if kk.endswith("/" + k))
      for k in ("incompleta", "inventada", "real")}
ta = {k: sum(v["achou"] for kk, v in rt.items() if kk.endswith("/" + k))
      for k in ("incompleta", "inventada", "real")}
tt["TOTAL"], ta["TOTAL"] = rt["TOTAL"]["de"], rt["TOTAL"]["achou"]
linha(f"transformer + alinhamento", ta, tt)

# --- teto aritmetico ------------------------------------------------------
n_inc = por_classe["incompleta"]; n = len(ouro)
teto = (n - n_inc) / n
alvo = achou_llm["TOTAL"] / n
print(f"\nTETO SEM RESOLVER `incompleta`: {n - n_inc}/{n} = {teto:.4f}")
print(f"  LLM isolado nesta metade:      {alvo:.4f}")
if alvo > teto:
    falta = -(-(int(alvo * n) - (n - n_inc)) // 1)
    print(f"  => empatar com o LLM exige acertar pelo menos {int(falta)} de "
          f"{n_inc} `incompleta`, MESMO com acerto perfeito no resto.")
else:
    print(f"  => o teto sozinho ja bastaria para empatar; `incompleta` nao "
          f"e obrigatoria (folga de {teto - alvo:.4f}).")
print(f"  transformer hoje em `incompleta`: {ta['incompleta']}/{tt['incompleta']}")
