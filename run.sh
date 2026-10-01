#!/usr/bin/env bash
# Ponto de entrada único da avaliação final.
#
#   bash run.sh <caminho_db> <pasta_txt> <arquivo_saida>
#
# Gera <arquivo_saida> no formato da submissão (CSV `documento_id,citacoes`).
# Roda offline: os pesos já têm de estar em ./artifacts (ou em $BRACIS_ARTEFATOS),
# o que `python baixar_pesos.py` faz uma vez (no Docker, durante o build).
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "uso: bash run.sh <caminho_db> <pasta_txt> <arquivo_saida>" >&2
    exit 2
fi

abs() { (cd "$(dirname "$1")" && printf '%s/%s\n' "$(pwd)" "$(basename "$1")"); }
DB="$(abs "$1")"
TXT="$(cd "$2" && pwd)"
mkdir -p "$(dirname "$3")"
SAIDA="$(abs "$3")"

cd "$(dirname "${BASH_SOURCE[0]}")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PY="${PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3

exec "$PY" -m solucao.executar --db "$DB" --txt "$TXT" --saida "$SAIDA"
