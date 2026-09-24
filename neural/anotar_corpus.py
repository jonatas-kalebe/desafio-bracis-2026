"""Anotação das janelas QUEBRADAS do corpus (`neural.minerar_corpus`) por subagentes,
com conferência por máquina.

    python -m neural.anotar_corpus pedidos --por-lote 60      # pedidos/*.md para subagentes
    python -m neural.anotar_corpus conferir                   # respostas/*.json -> treino_corpus.jsonl

Cada resposta lista, por janela, os trechos EXATOS (copiados com o ruído) e a
família. A conferência:
* o trecho tem de existir literalmente na janela (a `ocorrencia` desempata);
* spans não podem se sobrepor;
* trecho que as regras (`extrair`) acham e nenhuma anotação cobre vira região
  `IGNORAR` (sem rótulo no treino): o treino não pode aprender "O" em cima de
  uma citação que o anotador deixou passar, nem "citação" em cima do próprio
  processo do cabeçalho.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

PASTA = RAIZ / "dados_bracis" / "neural" / "corpus_quebrado"
FAMILIAS = {"IDENT", "NORMA", "GENER"}

INSTRUCOES = """Você é anotador de citações em textos jurídicos brasileiros REAIS, muitas vezes
com OCR ruim (letras trocadas por dígitos e vice-versa, texto espaçado, palavras
quebradas por hífen ou quebra de linha, uma palavra por linha, glifos estranhos).

Para CADA janela abaixo, marque TODAS as citações e só elas, nestas famílias:

* IDENT — decisão de tribunal identificada por NÚMERO: classe/sigla + número
  (`REsp 1.234.567/SP`, `AgRg no HC 289.078/PB`, `RE 595838`, `Recurso
  Extraordinário (RE) 595838`, `Apelação Cível nº 0001234-56.2019.8.26.0100`,
  `Acórdão 1.234/2019-TCU-Plenário`, `Acórdão CARF nº 9101-002.345`). O span vai do
  início da classe até o fim do número e da UF, se houver; NÃO inclui `Rel. Min.`,
  relator, órgão julgador, datas, `DJe`, nem parênteses/pontuação em volta.
* NORMA — dispositivo de lei com a lei identificada (`art. 22, inciso IV, da Lei
  n° 8.212/1991`, `art. 5º, LV, da CF`) ou súmula com número (`Súmula 7/STJ`,
  `Súmula Vinculante 10`). Lei sem artigo (`Lei nº 8.112/90` sozinha) NÃO é
  marcada. Artigo sem lei identificável (`art. 14 desta Lei`) é NORMA com
  "completa": false.
* GENER — julgado SEM número mas com âncora (tribunal + ano e/ou relator):
  `precedente do STJ de 2019, Rel. Min. Nancy Andrighi`. "completa": false.

NÃO marque: o número do PRÓPRIO processo (cabeçalho, "Autos nº", "Processo nº" do
caso em julgamento), atos administrativos (IN, Portaria, Resolução, Deliberação),
números de folha/protocolo/OAB, menções sem número nem âncora ("a jurisprudência
do STJ"), e citações CORTADAS pela borda da janela.

Copie cada trecho EXATAMENTE como aparece na janela — com o ruído, as quebras de
linha (escreva `\\n` no JSON) e os espaços. Não corrija nada. Se o mesmo trecho
aparece mais de uma vez na janela, use "ocorrencia" (1 = primeira).

Grave com a ferramenta Write, de uma vez, o arquivo indicado em SAIDA, um JSON:
{"<id da janela>": [{"trecho": "...", "familia": "IDENT|NORMA|GENER",
  "completa": true|false, "ocorrencia": 1}, ...], ...}
Janela sem nenhuma citação: lista vazia. Toda janela do lote precisa ter chave.
"""


def pedidos(por_lote: int) -> None:
    jan = [json.loads(l) for l in (PASTA / "janelas.jsonl").read_text(encoding="utf-8").split("\n") if l]
    dest = PASTA / "pedidos"
    dest.mkdir(exist_ok=True)
    for p in dest.glob("*.md"):
        p.unlink()
    for k in range(0, len(jan), por_lote):
        lote = jan[k:k + por_lote]
        nome = f"lote_{k // por_lote:02d}"
        corpo = [f"SAIDA: dados_bracis/neural/corpus_quebrado/respostas/{nome}.json\n", INSTRUCOES]
        for j in lote:
            corpo.append(f"\n===== JANELA {j['id']} ({j['tribunal']}, {j['ano']}) =====\n{j['texto']}\n===== FIM {j['id']} =====\n")
        (dest / f"{nome}.md").write_text("".join(corpo), encoding="utf-8")
    (PASTA / "respostas").mkdir(exist_ok=True)
    print(f"{len(jan)} janelas em {(len(jan) + por_lote - 1) // por_lote} lotes -> {dest}")


def _achar(texto: str, trecho: str, ocorrencia: int) -> int | None:
    pos = -1
    for _ in range(max(1, ocorrencia)):
        pos = texto.find(trecho, pos + 1)
        if pos < 0:
            return None
    return pos


#: A política do DESAFIO não é a do anotador do corpus. Medido (c14/c15 reprovadas):
#: "processo nº CNJ" marcado como precedente, "Regimento Interno do STF" como NORMA
#: e relator/tribunal ensinados como O ensinaram ao detector o contrário do que o
#: desafio pede. O que o corpus ensina fica restrito ao que o desafio chama de citação.
_RX_NAO_IDENT = re.compile(r"^\W*(?:processos?|proc\.|autos|n\.?\s*u\.?|ac[óo]rd[ãa]os?|evento)\b", re.I)
_RX_NORMA_OK = re.compile(r"\b(?:art(?:igo)?s?|s[úu]mulas?|enunciado|verbete|sv)\b", re.I)
_RX_REGIMENTO = re.compile(r"regimento|resolu[çc][ãa]o|portaria|instru[çc][ãa]o", re.I)
#: âncoras de GENER (relator, ministro, órgão, tribunal por extenso): no corpus elas
#: ficam FORA da citação, no desafio elas SÃO a citação genérica. Sem rótulo.
_RX_ANCORA = re.compile(
    r"\bRel(?:ator(?:a)?|\.)\s*(?:\(?a\)?\s*)?(?:p/\s*(?:o\s*)?ac[óo]rd[ãa]o\s*)?[:\-]?\s*[^,;()\n]{0,70}"
    r"|\bMinistr[oa]\s+[A-ZÁÉÍÓÚÂÊÔÃÕÇ][^,;()\n]{0,60}"
    r"|\b(?:Supremo Tribunal Federal|Superior Tribunal (?:de Justi[çc]a|Militar)"
    r"|Tribunal Superior (?:do Trabalho|Eleitoral)|STF|STJ|TST|TSE|STM)\b"
    r"|\b(?:Primeira|Segunda|Terceira|Quarta|Quinta|Sexta)\s+(?:Turma|Se[çc][ãa]o)\b|\bPleno\b|\bDJ[eE]?\b[^,;)\n]{0,20}",
    re.I)


def politica_do_desafio(t: str, spans: list[dict], motivos: Counter) -> list[dict]:
    """Spans anotados -> spans compatíveis com a política do desafio. O que não
    passa vira IGNORAR (sem rótulo), nunca O; âncoras de GENER também."""
    from classes import cadeia
    from layout import normalizar
    saida = []
    for s in spans:
        trecho = t[s["inicio"]:s["fim"]]
        if s["familia"] == "IDENT":
            ok = bool(cadeia(normalizar(trecho))) and not _RX_NAO_IDENT.search(trecho)
        elif s["familia"] == "NORMA":
            ok = bool(_RX_NORMA_OK.search(trecho)) and not _RX_REGIMENTO.search(trecho)
        else:
            ok = True
        if not ok:
            motivos[f"fora_da_politica_{s['familia']}"] += 1
            s = {**s, "familia": "IGNORAR", "laya": "IGNORAR", "origem": "fora_da_politica"}
        saida.append(s)
    for m in _RX_ANCORA.finditer(t):
        if not any(m.end() > s["inicio"] and m.start() < s["fim"] for s in saida):
            saida.append({"inicio": m.start(), "fim": m.end(), "familia": "IGNORAR", "laya": "IGNORAR",
                          "origem": "ancora_gener"})
            motivos["ancoras_ignoradas"] += 1
    return saida


def conferir() -> Path:
    from extrair import extrair
    jan = {j["id"]: j for j in (json.loads(l) for l in
                                (PASTA / "janelas.jsonl").read_text(encoding="utf-8").split("\n") if l)}
    motivos, docs = Counter(), []
    for arq in sorted((PASTA / "respostas").glob("lote_*.json")):
        resp = json.loads(arq.read_text(encoding="utf-8"))
        for jid, anots in resp.items():
            j = jan.get(jid)
            if j is None:
                motivos["id_desconhecido"] += 1
                continue
            t, spans, ok = j["texto"], [], True
            for a in anots or []:
                fam = a.get("familia")
                ini = _achar(t, a.get("trecho") or "", int(a.get("ocorrencia") or 1)) if a.get("trecho") else None
                if fam not in FAMILIAS or ini is None:
                    motivos["trecho_nao_encontrado" if ini is None else "familia_invalida"] += 1
                    ok = False
                    break
                fim = ini + len(a["trecho"])
                if any(not (fim <= s["inicio"] or ini >= s["fim"]) for s in spans):
                    motivos["sobreposicao"] += 1
                    ok = False
                    break
                completa = a.get("completa", fam != "GENER")
                spans.append({"inicio": ini, "fim": fim, "familia": fam,
                              "laya": "COMPLETA" if completa else "INCOMPLETA", "origem": "corpus"})
            if not ok:
                continue
            # Trecho que as regras marcam e o anotador não: o próprio processo do
            # cabeçalho, ato administrativo, ruído da regra — ou uma citação que o
            # anotador deixou passar. Não dá para saber qual: a região fica SEM
            # rótulo no treino (`IGNORAR`, -100), em vez de jogar a janela fora.
            ignorar = [{"inicio": r.inicio, "fim": r.fim, "familia": "IGNORAR", "laya": "IGNORAR",
                        "origem": "regra_sem_anotacao"}
                       for r in extrair(t) if not any(r.fim > s["inicio"] and r.inicio < s["fim"] for s in spans)]
            motivos["regioes_ignoradas"] += len(ignorar)
            spans = politica_do_desafio(t, spans + ignorar, motivos)
            motivos["aceita"] += 1
            docs.append({"doc_id": jid, "nivel": 2, "tribunal": j["tribunal"], "tipo_janela": j["tipo"],
                         "texto": t, "spans": sorted(spans, key=lambda s: s["inicio"])})
    saida = PASTA / "treino_corpus.jsonl"
    saida.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    resumo = {"janelas_aceitas": len(docs), "motivos": motivos,
              "familias": Counter(s["familia"] for d in docs for s in d["spans"]),
              "por_tribunal": Counter(d["tribunal"] for d in docs),
              "sem_citacao": sum(not d["spans"] for d in docs)}
    (PASTA / "MANIFESTO_anotacao.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False))
    return saida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modo", choices=["pedidos", "conferir"])
    ap.add_argument("--por-lote", type=int, default=60)
    a = ap.parse_args()
    pedidos(a.por_lote) if a.modo == "pedidos" else conferir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
