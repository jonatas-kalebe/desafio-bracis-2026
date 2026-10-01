# Desafio BRACIS 2026 × Jusbrasil — Caça-Alucinações
#
#   docker build -t caca-alucinacoes .
#   docker run --rm --gpus all --network none \
#       -v /caminho/dados:/dados -v /caminho/saida:/saida \
#       caca-alucinacoes /dados/desafio1_bracis.db /dados/txt /saida/submission.csv
#
# O build é o único passo com internet (pacotes + pesos do Hugging Face na revisão
# fixa de neural/PESOS.json, conferidos por sha256). A execução roda offline.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    BRACIS_ARTEFATOS=/opt/pesos

WORKDIR /opt/caca-alucinacoes

COPY requirements.txt .
RUN pip install -r requirements.txt

# Pesos numa camada própria: só baixa de novo se o manifesto mudar.
COPY neural/PESOS.json neural/PESOS.json
COPY baixar_pesos.py .
RUN python baixar_pesos.py --destino /opt/pesos

COPY . .

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

ENTRYPOINT ["bash", "run.sh"]
