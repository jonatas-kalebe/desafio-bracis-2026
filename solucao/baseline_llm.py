"""O GPT resolvendo o desafio, medido pela métrica oficial — o outro lado da régua.

    python -m solucao.baseline_llm --preparar        # gera o lote e o pedido
    python -m solucao.baseline_llm --pontuar         # lê a resposta e mede

POR QUE ESTE NÚMERO FALTAVA
---------------------------
O alvo declarado é "F1 pelo menos no nível de uma LLM forte". Sem medir a
LLM **no mesmo conjunto e com a mesma métrica**, a comparação é retórica.
Este módulo produz o número que falta.

A LLM DEVOLVE TEXTO, NÃO OFFSET
-------------------------------
O pedido é `{"trecho": ..., "classificacao": ...}` — sem `inicio`/`fim`. A
localização é feita aqui, procurando o trecho no documento.

Não é conveniência: é a correção de um erro conhecido. LLM erra contagem de
caractere com facilidade, e o projeto já tem um módulo inteiro
(`tagger/teacher/reparar_offsets.py`) só para consertar offset devolvido por
modelo. Pedir o texto e localizar em seguida elimina a classe de erro em vez
de remediá-la — e o que a métrica cobra é o span, então um offset errado
custaria exatamente como uma citação não encontrada.

Ocorrência repetida é resolvida pela ordem: a primeira aparição ainda não
usada. Quando o trecho não é encontrado no texto, a citação é **descartada e
contada** — nunca aproximada, porque um span aproximado que casa por acaso
inflaria o baseline.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))

from gabarito import carregar, documentos, texto_do_documento  # noqa: E402

RAIZ = AQUI.parent
TRABALHO = RAIZ / "baseline_llm"
DEL = Path.home() / ".claude" / "delegacao" / "del.mjs"

PEDIDO = """\
Você é anotador especialista em jurisprudência brasileira.

Leia `{entrada}` (JSONL: um acórdão por linha, campos `documento_id` e `texto`).

Para CADA acórdão, encontre TODAS as citações a jurisprudência e a legislação
e classifique cada uma em exatamente uma destas três classes:

- `real`       — a citação identifica uma decisão ou norma que existe.
- `inventada`  — tem forma de citação, mas o referente não existe (número,
                 relator ou ano fabricados).
- `incompleta` — fala de um julgado sem permitir chegar a ele: traz tribunal,
                 ano e/ou relator, mas não o número
                 ("julgado do STF de 2024, Rel. Dias Toffoli").

Escreva em `{saida}` um objeto JSON por linha, um por acórdão, no formato:

{{"documento_id": "...", "citacoes": [{{"trecho": "...", "classificacao": "real"}}]}}

REGRAS DURAS:
- `trecho` deve ser uma cópia LITERAL do texto do acórdão, do primeiro ao
  último caractere da citação, incluindo acentos, espaços e quebras de linha.
  Não normalize, não corrija, não abrevie.
- Não invente citação que não está no texto.
- Marque apenas a expressão que identifica; não arraste a oração inteira.
- Três citações numa enumeração são três entradas, nunca uma.
- Não escreva nada além do arquivo de saída.
"""


def preparar() -> Path:
    TRABALHO.mkdir(parents=True, exist_ok=True)
    entrada = TRABALHO / "entrada.jsonl"
    with entrada.open("w", encoding="utf-8") as fh:
        for doc in documentos(RAIZ):
            fh.write(json.dumps(
                {"documento_id": doc, "texto": texto_do_documento(doc, RAIZ)},
                ensure_ascii=False) + "\n")
    print(f"{entrada}: {len(documentos(RAIZ))} acórdãos")
    return entrada


def _localizar(texto: str, trecho: str, usados: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Primeira ocorrência ainda não usada. `None` se o trecho não existe."""
    if not trecho:
        return None
    inicio = 0
    while True:
        i = texto.find(trecho, inicio)
        if i < 0:
            return None
        f = i + len(trecho)
        if not any(a < f and i < b for a, b in usados):
            return i, f
        inicio = i + 1


def pontuar(saida: Path) -> dict:
    import pandas as pd

    sys.path.insert(0, str(RAIZ))
    import kaggle_metric as KM

    respostas: dict[str, list] = {}
    for linha in saida.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha:
            continue
        try:
            o = json.loads(linha)
        except ValueError:
            continue
        respostas[o.get("documento_id")] = o.get("citacoes") or []

    cits = carregar(RAIZ)
    ouro: dict[str, list] = collections.defaultdict(list)
    nivel: dict[str, int] = {}
    for c in cits:
        ouro[c.documento_id].append(c)
        nivel[c.documento_id] = c.nivel

    perdidos = 0
    linhas_sol, linhas_sub = [], []
    for doc in sorted(ouro):
        texto = texto_do_documento(doc, RAIZ)
        usados: list[tuple[int, int]] = []
        partes = []
        for c in respostas.get(doc, []):
            pos = _localizar(texto, c.get("trecho") or "", usados)
            if pos is None:
                perdidos += 1
                continue
            usados.append(pos)
            classe = c.get("classificacao")
            if classe not in ("real", "inventada", "incompleta"):
                perdidos += 1
                continue
            partes.append(f"{pos[0]},{pos[1]},{classe},-")
        linhas_sub.append((doc, "|".join(partes) or "-"))
        linhas_sol.append((
            doc, nivel[doc],
            "|".join(
                f"{c.inicio},{c.fim},{c.classificacao},{c.id_canonico or '-'}"
                for c in sorted(ouro[doc], key=lambda x: x.inicio)
            ) or "-",
        ))

    r = KM.avaliar(
        pd.DataFrame(linhas_sol, columns=["documento_id", "nivel", "citacoes"]),
        pd.DataFrame(linhas_sub, columns=["documento_id", "citacoes"]),
    )
    r["citacoes_devolvidas"] = sum(len(v) for v in respostas.values())
    r["descartadas_por_trecho_inexistente"] = perdidos
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preparar", action="store_true")
    ap.add_argument("--rodar", action="store_true", help="chama o codex")
    ap.add_argument("--pontuar", action="store_true")
    ap.add_argument("--tier", default="heavy")
    ap.add_argument("--saida", type=Path, default=TRABALHO / "saida.jsonl")
    args = ap.parse_args()

    if args.preparar or args.rodar:
        entrada = preparar()
    if args.rodar:
        raiz_repo = RAIZ.parents[1]
        pedido = PEDIDO.format(
            entrada=entrada.relative_to(raiz_repo).as_posix(),
            saida=args.saida.relative_to(raiz_repo).as_posix(),
        )
        print("chamando codex…", flush=True)
        p = subprocess.run(
            ["node", str(DEL), "codex", pedido, "--write", "--tier", args.tier,
             "--timeout-s", "3000"],
            cwd=raiz_repo, capture_output=True, text=True, encoding="utf-8",
            errors="replace",
        )
        print((p.stdout or "")[-1500:])
        if p.returncode != 0:
            print((p.stderr or "")[-800:])
            return 1
    if args.pontuar or args.rodar:
        if not args.saida.exists():
            print(f"sem resposta em {args.saida}")
            return 2
        print(json.dumps(pontuar(args.saida), ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
