"""laya_b — especializar a Laya na tarefa do transformer B (catraca VALID/INVALID).

Três braços, um único termômetro jurídico externo (LeNER-Br + UlyssesNER-Br, lacrado):
  • laya_native  — Laya inteira; B como pergunta `choice` VALID/INVALID; treino RLCD/GRPO nativo.
  • baseline_b   — encoder DA MESMA Laya sob a cabeça de span do B clássico (treino_mmbert_b).
  • control      — Laya original congelada (M0); nunca treina; só é medida.

O número que decide o B é SafeReduction@R99 (podar candidatos mantendo >=99% do recall do gold),
NÃO F1. O termômetro é guardrail (esquecimento catastrófico / capacidade jurídica geral), nunca a
função objetivo — e NÃO é o benchmark PortuLex. Ver README.md e o contrato portado em io_b.py.
"""

__all__ = ["config", "io_b", "thermometer", "metrics", "scorer", "probe", "dapt",
           "baseline_b", "promote"]

VERSION = "laya-b-pacote-v1"
