"""Caminhos e ambiente. TUDO ancorado em $LAYA_B_ROOT (deve ser o volume persistente/PVC).

Regra de ouro: nada é escrito fora de ROOT. Se o pod reiniciar, ROOT (no PVC) sobrevive e o
cache do HF fica dentro dele — não rebaixa nem rebaixa nem rebaixa o download.
"""

from __future__ import annotations

import os
from pathlib import Path


def _root() -> Path:
    r = os.environ.get("LAYA_B_ROOT")
    if not r:
        r = str(Path(os.environ.get("HOME", str(Path.home()))) / "laya-juris-br")
    return Path(r)


ROOT = _root()

SRC = ROOT / "src"
MODELS = ROOT / "models"
DATA = ROOT / "data"
CHECKPOINTS = ROOT / "checkpoints"
BENCHMARKS = ROOT / "benchmarks"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
CACHE = ROOT / "cache"

# modelos
LAYA_DIR = MODELS / "laya-multilingual"      # M0 e backbone das 3 linhas
MMBERT_DIR = MODELS / "mmbert-base"          # referência AutoModelForMaskedLM

# dados
LEGALPT_DIR = DATA / "legalpt"
JURIS_DIR = DATA / "jurisprudencia"          # sua jurisprudência (misturada no DAPT p/ variedade)
TAPT_DIR = DATA / "tapt"                      # corpus SEPARADO p/ estágio TAPT dedicado (opcional)
# seed de jurisprudência que ACOMPANHA o pacote (15 tribunais, ~120MB) — usado se JURIS_DIR vazio
JURIS_SEED = Path(__file__).resolve().parent.parent / "dados" / "jurisprudencia_seed"
# silver do transformer B (choice VALID/INVALID, formato nativo Laya) que acompanha o pacote
SILVER_B = Path(__file__).resolve().parent.parent / "dados" / "silver_b" / "silver_b.jsonl"
# massa BRACIS (Laya-nativa, eixos B_VALID + B_CLASSE real/incompleta/inventada/nao_ref; LEI 1ª classe)
BRACIS_TRAIN = Path(__file__).resolve().parent.parent / "dados" / "bracis_train" / "bracis_train.jsonl"
# 20 platinum (ouro humano) em formato NATIVO Laya {state,questions,gold}; aponte p/ o seu arquivo.
# Se não existir, o currículo roda só a massa e avisa. NUNCA aponte para os 26 docs do BRACIS.
PLATINUM_B = DATA / "platinum_b" / "platinum_b.jsonl"

# termômetro jurídico externo — datasets PÚBLICOS originais, medidos SEPARADAMENTE.
# NÃO é o benchmark PortuLex e não finge reproduzi-lo (LeNER-Br + UlyssesNER-Br crus, via Hub).
LENER_HF = "peluz/lener_br"
ULYSSES_HF = "ulysses-camara/ulysses-ner-br"

# benchmark lacrado (seed fixa + sha256)
THERMO_JSONL = BENCHMARKS / "termometro_juridico_v1.jsonl"
THERMO_SHA = BENCHMARKS / "termometro_juridico_v1.sha256"
THERMO_SEALED = BENCHMARKS / "sealed" / "termometro_final"

# B dev (a tarefa real). Aponte para o JSONL derivado dos seus packets; smoke acompanha o pacote.
B_DEV_JSONL = DATA / "b_dev" / "b_dev.jsonl"
B_DEV_SMOKE = Path(__file__).resolve().parent.parent / "dados" / "b_dev_smoke.jsonl"

# relatório único (uma linha por avaliação de checkpoint)
PROGRESS_CSV = REPORTS / "progress.csv"

# seed do termômetro — FIXA para sempre. Muda os bytes -> muda a régua -> curva inválida.
THERMO_SEED = 20260921

DIRS = [SRC, MODELS, DATA, CHECKPOINTS, BENCHMARKS, REPORTS, LOGS, CACHE,
        LEGALPT_DIR, JURIS_DIR, TAPT_DIR, THERMO_SEALED, B_DEV_JSONL.parent,
        CACHE / "hf", CACHE / "datasets", CHECKPOINTS / "candidates", CHECKPOINTS / "champion"]


def garantir_dirs() -> None:
    for d in DIRS:
        d.mkdir(parents=True, exist_ok=True)


def resumo() -> dict:
    return {"ROOT": str(ROOT), "existe": ROOT.exists(),
            "HF_HOME": os.environ.get("HF_HOME", "(não setado)"),
            "laya": str(LAYA_DIR), "lener_hf": LENER_HF, "ulysses_hf": ULYSSES_HF,
            "termometro": str(THERMO_JSONL), "progress": str(PROGRESS_CSV)}
