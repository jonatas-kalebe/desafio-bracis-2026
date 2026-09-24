"""Minera JANELAS com citações QUEBRADAS no corpus de jurisprudência do TCC
(`dataset_brasileiro/dados/corpus`, 3,5 mi decisões, 15 tribunais).

Ruído REAL, que nenhum gerador sintético imita por inteiro: OCR de acórdão
digitalizado, texto espaçado, hifenização, número com letra, glifo trocado.

1. Varre uma amostra de cada tribunal e pontua cada documento pelos sinais de
   quebra (letra de OCR dentro de número, texto espaçado, `�`, hífen de fim de
   linha dentro de número), normalizados pelo tamanho.
2. Nos PIORES documentos de cada tribunal, recorta janelas (~600 caracteres) em
   volta de:
   * `ruidosa`: citação que as regras acham, mas com ruído no próprio trecho;
   * `perdida`: pista de citação (`Rel. Min.`, `DJe`, `julgado em`, classe + dígito)
     sem nenhum span das regras perto — provável citação que as regras perdem.
3. Grava `janelas.jsonl`; a anotação (spans exatos por família) é feita por
   subagentes e conferida por máquina (`neural.anotar_corpus`).

    python -m neural.minerar_corpus --por-tribunal 20000 --janelas 45 --semente 20260924
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
import re
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

CORPUS = RAIZ / "dataset_brasileiro" / "dados" / "corpus" / "data" / "v2"
SAIDA = RAIZ / "dados_bracis" / "neural" / "corpus_quebrado"

_OCR_NUM = re.compile(r"\d[lIOoSZBg]\d|\d{2,}[lIOSZB](?![A-Za-zÀ-ÿ])|(?<![A-Za-zÀ-ÿ])[lIOSZB]\d{2,}")
_ESPACADO = re.compile(r"(?:(?<!\S)\S ){6,}\S(?!\S)")
_ESTRANHO = re.compile(r"[��]|[^\x00-\x7fÀ-ÿºª°§–—“”‘’•…€]")
_HIFEN_NUM = re.compile(r"\d[.\-]?-\s*\n\s*\d")
_PISTA = re.compile(
    r"\bRel(?:ator(?:a)?|\.)\s*(?:\(?a\)?\s*)?(?:p/\s*(?:o\s*)?ac[óo]rd[ãa]o\s*)?Min|\bDJ[eE]?\s+(?:de\s+)?\d"
    r"|\bjulgad[oa]\s+em\s+\d|\b(?:REsp|AgRg|AgInt|EDcl|HC|RHC|RE|ARE|AI|MS|RMS|Rcl|AREsp|ADI|AC|Ap)\b\W{0,3}"
    r"(?:n\W{0,3})?[\dlIOS]", re.I)
_SINAIS_TRECHO = re.compile(r"\d[lIOoSZBg]\d|[lIOSZB]\d{2}|\d{2}[lIOSZB]|(?:\S ){4,}\S|\n|[��]|\d-\s")


def nota_documento(t: str) -> float:
    if len(t) < 800:
        return 0.0
    n = (3 * len(_OCR_NUM.findall(t)) + 2 * len(_ESPACADO.findall(t))
         + len(_ESTRANHO.findall(t)) + 3 * len(_HIFEN_NUM.findall(t)))
    return n / (len(t) / 1000)


def _janela(t: str, a: int, b: int, rng: random.Random, larg: int = 600) -> tuple[int, int]:
    folga = max(0, larg - (b - a))
    ini = max(0, a - rng.randint(folga // 3, 2 * folga // 3 + 1))
    fim = min(len(t), ini + max(larg, b - a + 80))
    while ini > 0 and not t[ini - 1].isspace() and a - ini < larg:
        ini -= 1                                   # não corta palavra
    while fim < len(t) and not t[fim].isspace():
        fim += 1
    return ini, fim


def janelas_do_documento(t: str, rng: random.Random, max_por_doc: int = 2) -> list[dict]:
    from extrair import extrair
    spans = extrair(t)
    cobertos = [(s.inicio, s.fim) for s in spans]
    achados = []
    for s in spans:
        if s.familia == "identificada" and _SINAIS_TRECHO.search(s.trecho):
            achados.append(("ruidosa", s.inicio, s.fim))
    for m in _PISTA.finditer(t):
        if not any(a - 120 <= m.start() <= b + 40 for a, b in cobertos):
            achados.append(("perdida", m.start(), m.end()))
    rng.shuffle(achados)
    saida, usados = [], []
    for tipo, a, b in achados:
        if len(saida) >= max_por_doc:
            break
        ini, fim = _janela(t, a, b, rng)
        if any(not (fim <= x or ini >= y) for x, y in usados):
            continue
        usados.append((ini, fim))
        saida.append({"tipo": tipo, "inicio": ini, "fim": fim, "texto": t[ini:fim]})
    return saida


def minerar(por_tribunal: int, n_janelas: int, semente: int, top_docs: int = 400) -> Path:
    import pyarrow.parquet as pq
    rng = random.Random(semente)
    SAIDA.mkdir(parents=True, exist_ok=True)
    todas, resumo = [], {}
    for pasta in sorted(CORPUS.glob("p_tribunal=*")):
        trib = pasta.name.split("=", 1)[1]
        arquivos = sorted(pasta.rglob("*.parquet"))
        rng.shuffle(arquivos)
        t0, vistos, heap = time.time(), 0, []
        for arq in arquivos:
            if vistos >= por_tribunal:
                break
            pf = pq.ParquetFile(arq)
            ano = next((p.split("=", 1)[1] for p in arq.parts if p.startswith("p_year=")), "")
            for rg in range(pf.num_row_groups):
                if vistos >= por_tribunal:
                    break
                tab = pf.read_row_group(rg, columns=["normalized_hash", "texto_integral"])
                for h, txt in zip(tab.column("normalized_hash").to_pylist(),
                                  tab.column("texto_integral").to_pylist()):
                    vistos += 1
                    nota = nota_documento(txt or "")
                    if nota <= 0:
                        continue
                    item = (nota, h, ano, txt)
                    if len(heap) < top_docs:
                        heapq.heappush(heap, item)
                    elif nota > heap[0][0]:
                        heapq.heapreplace(heap, item)
        piores = sorted(heap, reverse=True)
        jan_trib = []
        for nota, h, ano, txt in piores:
            if len(jan_trib) >= n_janelas:
                break
            for j in janelas_do_documento(txt, rng):
                jan_trib.append({"tribunal": trib, "ano": ano, "doc": h, "nota_doc": round(nota, 2), **j})
        for j in jan_trib[:n_janelas]:
            j["id"] = "cq_" + hashlib.sha256(f"{j['doc']}:{j['inicio']}".encode()).hexdigest()[:12]
            todas.append(j)
        resumo[trib] = {"docs_vistos": vistos, "piores": len(piores),
                        "nota_mediana_piores": round(piores[len(piores) // 2][0], 2) if piores else None,
                        "janelas": min(len(jan_trib), n_janelas), "segundos": round(time.time() - t0)}
        print(trib, resumo[trib], flush=True)
    with (SAIDA / "janelas.jsonl").open("w", encoding="utf-8") as fh:
        for j in todas:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    (SAIDA / "MANIFESTO_mineracao.json").write_text(json.dumps({
        "origem": str(CORPUS.relative_to(RAIZ)), "semente": semente, "por_tribunal": por_tribunal,
        "janelas_por_tribunal": n_janelas, "total": len(todas), "por_tribunal_resumo": resumo,
        "tipos": {t: sum(j["tipo"] == t for j in todas) for t in ("ruidosa", "perdida")},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return SAIDA


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--por-tribunal", type=int, default=20000, help="docs varridos por tribunal")
    ap.add_argument("--janelas", type=int, default=45, help="janelas por tribunal")
    ap.add_argument("--semente", type=int, default=20260924)
    a = ap.parse_args()
    minerar(a.por_tribunal, a.janelas, a.semente)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
