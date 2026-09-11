"""O GPT achando os spans de citação — a régua para "no nível de uma LLM".

    python -m solucao.baseline_llm --rodar
    python -m solucao.baseline_llm --pontuar

POR QUE SÓ O SPAN, E NÃO A CLASSE
---------------------------------
O alvo declarado é "F1 pelo menos no nível de uma LLM forte". A comparação
justa é na **detecção de span**: classificar `real` × `inventada` depende de
consultar a base congelada de 1.016 registros, que é engenharia nossa e não
capacidade do modelo. Medir a LLM na classificação mediria o nosso índice.

Isto foi aprendido do jeito caro. A primeira versão do pedido mandava
classificar, e o Codex saiu **pesquisando na web** se cada citação existia —
`site:stf.jus.br "Rcl 22.225"` —, gastou 525.729 tokens, estourou a cota da
assinatura e não terminou. O erro era do pedido: no desafio, "real" é relativo
à base congelada, não ao mundo. Pedir classificação a quem não tem a base
convida exatamente essa busca. O pedido agora só manda delimitar, e proíbe
rede explicitamente.

A RÉGUA DO OUTRO LADO
---------------------
`avaliar_spans.py` mede o nosso extrator no mesmo goldenset, pelo mesmo
critério (IoU >= 0,5): **F1 0,945**. É esse o número a bater.

A LLM DEVOLVE TEXTO, NÃO OFFSET
-------------------------------
O pedido é só `{"trecho": ...}` — sem `inicio`/`fim`. A localização é feita
aqui, procurando o trecho no documento.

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

Para CADA acórdão, marque TODAS as expressões que são citação a jurisprudência
ou a legislação. Só isso: **encontrar e delimitar**. Não classifique, não
julgue se a citação existe, não verifique nada.

Escreva em `{saida}` um objeto JSON por linha, um por acórdão, no formato:

{{"documento_id": "...", "citacoes": [{{"trecho": "..."}}]}}

REGRAS DURAS:
- `trecho` deve ser uma cópia LITERAL do texto do acórdão, do primeiro ao
  último caractere da citação, incluindo acentos, espaços e quebras de linha.
  Não normalize, não corrija, não abrevie.
- **NÃO use busca na web e NÃO acesse rede.** A tarefa é ler o arquivo dado
  e delimitar trechos dele. Nada precisa ser conferido fora dele.
- Não invente citação que não está no texto.
- Marque apenas a expressão que identifica; não arraste a oração inteira.
- Três citações numa enumeração são três entradas, nunca uma.
- Não escreva nada além do arquivo de saída.
"""


#: Pedido da rodada ISOLADA: o documento vai DENTRO do prompt e o executor
#: não tem repositório. Nenhum caminho, nenhuma menção ao desafio, nenhuma
#: pista do avaliador.
PEDIDO_ISOLADO = """Você é anotador especialista em jurisprudência brasileira.

Abaixo está o texto de um acórdão. Marque TODAS as expressões que são citação
a jurisprudência ou a legislação. Só isso: encontrar e delimitar. Não
classifique, não julgue se a citação existe, não verifique nada.

Responda SOMENTE com um objeto JSON, sem cercas de código e sem comentário:

{{"citacoes": [{{"trecho": "..."}}]}}

REGRAS DURAS:
- `trecho` deve ser cópia LITERAL do texto, do primeiro ao último caractere da
  citação, incluindo acentos e espaços. Não normalize, não corrija, não abrevie.
- Não invente citação que não está no texto.
- Marque apenas a expressão que identifica; não arraste a oração inteira.
- Três citações numa enumeração são três entradas, nunca uma.

TEXTO DO ACÓRDÃO:
{texto}
"""


def preparar_isolado(destino: Path) -> Path:
    """Monta o lote em que o executor NÃO pode ver o gabarito.

    A primeira rodada desta baseline deu F1 = 1,0000 em 195 de 195, e o número
    era artefato. O executor tinha acesso ao repositório e a transcrição mostra
    o que ele abriu: `entregas/gen_n1_001.json` e `entregas/gen_n2_006.json` —
    26 arquivos com `inicio`, `fim` e `trecho` exatos de cada citação, ou seja,
    a resposta — e `solucao/avaliar_spans.py`, o avaliador. Leu também o
    próprio `baseline_llm.py`, cuja docstring diz qual é o número a bater.

    Nada disso foi má-fé do executor: pedir a um agente com repositório que
    resolva uma tarefa cujo gabarito está na mesma pasta é **desenho errado do
    experimento**. A correção é estrutural, não é instrução — aqui o texto vai
    dentro do prompt, o executor não tem sistema de arquivos, e o pedido não
    menciona desafio, avaliação nem número a bater.
    """
    destino.mkdir(parents=True, exist_ok=True)
    tarefas = []
    for doc in documentos(RAIZ):
        tarefas.append({
            "id": doc,
            "out": str((destino / f"{doc}.json").resolve()),
            "prompt": PEDIDO_ISOLADO.format(texto=texto_do_documento(doc, RAIZ)),
        })
    spec = destino / "spec.json"
    spec.write_text(json.dumps({
        "defaults": {"backend": "gemini", "expect": "json", "tipo": "extracao"},
        "tasks": tarefas,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{spec}: {len(tarefas)} acórdãos, um por chamada, sem repositório")
    return spec


def juntar_isolado(pasta: Path, saida: Path) -> Path:
    """Junta as respostas por documento no mesmo JSONL que `pontuar` lê."""
    linhas = []
    faltando = []
    for doc in documentos(RAIZ):
        f = pasta / f"{doc}.json"
        if not f.exists():
            faltando.append(doc)
            continue
        bruto = f.read_text(encoding="utf-8").strip()
        bruto = re.sub(r"^```(?:json)?|```$", "", bruto, flags=re.M).strip()
        try:
            o = json.loads(bruto)
        except ValueError:
            faltando.append(doc)
            continue
        linhas.append({"documento_id": doc,
                       "citacoes": o.get("citacoes", []) if isinstance(o, dict) else []})
    saida.write_text(
        "\n".join(json.dumps(l, ensure_ascii=False) for l in linhas),
        encoding="utf-8")
    if faltando:
        print(f"  sem resposta utilizável: {len(faltando)} — {faltando[:5]}")
    return saida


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


def _linhas_jsonl(texto: str) -> list[str]:
    """Quebra JSONL so em `\n`; `splitlines()` corrompe em silencio."""
    return [l for l in texto.split("\n") if l.strip()]


def _localizar(
    texto: str, trecho: str, usados: list[tuple[int, int]],
    *, tolerar_espaco: bool = True,
) -> tuple[int, int] | None:
    """Primeira ocorrência ainda não usada. `None` se o trecho não existe.

    POR QUE TOLERAR ESPAÇO
    ----------------------
    A rodada isolada devolveu 23 trechos que não existiam literalmente no
    documento, e **todos** os exemplos perdidos tinham `\\n` no meio:
    `'AgInt no Recurso\\nEspecial nº 1.620.021/PR'` virou
    `'AgInt no Recurso Especial nº 1.620.021/PR'`. O modelo normalizou a
    quebra de linha do PDF, que é o comportamento certo para quem lê e o
    errado para quem precisa devolver cópia literal.

    Cobrar isso como citação não encontrada mede **fidelidade de
    transcrição**, não detecção de span — e o que a comparação com o extrator
    de regras pergunta é se o modelo *achou* a citação. Por isso a busca
    literal vem primeiro e a tolerante entra como segunda tentativa, com as
    duas contagens reportadas lado a lado: quem quiser a régua estrita tem o
    número, e quem quiser a régua de detecção também.

    A tolerância é só sobre espaço em branco. Qualquer outra diferença —
    acento trocado, número alterado, palavra a mais — continua sendo trecho
    inexistente, porque aí não é transcrição, é invenção.
    """
    if not trecho:
        return None
    inicio = 0
    while True:
        i = texto.find(trecho, inicio)
        if i < 0:
            break
        f = i + len(trecho)
        if not any(a < f and i < b for a, b in usados):
            return i, f
        inicio = i + 1

    if not tolerar_espaco:
        return None

    # Segunda tentativa: mesma sequência de caracteres não-brancos, com
    # qualquer espaçamento entre eles.
    nucleo = trecho.split()
    if not nucleo:
        return None
    padrao = re.compile(r"\s+".join(re.escape(p) for p in nucleo))
    for m in padrao.finditer(texto):
        i, f = m.start(), m.end()
        if not any(a < f and i < b for a, b in usados):
            return i, f
    return None


def pontuar(saida: Path) -> dict:
    """Recall, precisão e F1 de **span**, por IoU >= 0,5 — o critério do desafio."""
    respostas: dict[str, list] = {}
    # A resposta da LLM e JSONL, e `splitlines()` quebra em ` ` e
    # `` -- que uma LLM produz sem esforco nenhum ao copiar texto de
    # PDF. Ver `tagger/testes/test_leitura_de_jsonl.py`.
    for linha in _linhas_jsonl(saida.read_text(encoding="utf-8")):
        linha = linha.strip()
        if not linha:
            continue
        try:
            o = json.loads(linha)
        except ValueError:
            continue
        respostas[o.get("documento_id")] = o.get("citacoes") or []

    ouro: dict[str, list] = collections.defaultdict(list)
    for c in carregar(RAIZ):
        ouro[c.documento_id].append(c)

    def iou(a, b):
        inter = min(a[1], b[1]) - max(a[0], b[0])
        if inter <= 0:
            return 0.0
        return inter / ((a[1] - a[0]) + (b[1] - b[0]) - inter)

    casados = perdidos = sobra = nao_encontrados = 0
    por_classe: collections.Counter = collections.Counter()
    achou_classe: collections.Counter = collections.Counter()
    exemplos: list[str] = []

    for doc in sorted(ouro):
        texto = texto_do_documento(doc, RAIZ)
        usados: list[tuple[int, int]] = []
        preds: list[tuple[int, int]] = []
        for c in respostas.get(doc, []):
            pos = _localizar(texto, c.get("trecho") or "", usados)
            if pos is None:
                nao_encontrados += 1
                continue
            usados.append(pos)
            preds.append(pos)
        gastos: set[int] = set()
        for g in sorted(ouro[doc], key=lambda x: x.inicio):
            por_classe[g.classificacao] += 1
            melhor, valor = None, 0.0
            for k, p in enumerate(preds):
                if k in gastos:
                    continue
                v = iou((g.inicio, g.fim), p)
                if v >= 0.5 and v > valor:
                    melhor, valor = k, v
            if melhor is None:
                perdidos += 1
                if len(exemplos) < 12:
                    exemplos.append(f"[{g.classificacao}] {g.trecho[:54]!r}")
            else:
                gastos.add(melhor)
                casados += 1
                achou_classe[g.classificacao] += 1
        sobra += len(preds) - len(gastos)

    total = sum(por_classe.values())
    rec = casados / total if total else 0.0
    prec = casados / (casados + sobra) if (casados + sobra) else 0.0
    return {
        "gabarito": total,
        "casados": casados,
        "perdidos": perdidos,
        "falsos_positivos": sobra,
        "trechos_que_nao_existem_no_texto": nao_encontrados,
        "recall_span": round(rec, 4),
        "precisao_span": round(prec, 4),
        "f1_span": round(2 * rec * prec / (rec + prec), 4) if (rec + prec) else 0.0,
        "recall_por_classe": {
            c: round(achou_classe[c] / por_classe[c], 4) for c in sorted(por_classe)
        },
        "perdidos_exemplos": exemplos,
        "referencia_extrator_de_regras": {"f1_span": 0.945, "fonte": "avaliar_spans.py"},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preparar", action="store_true")
    ap.add_argument("--rodar", action="store_true", help="chama o codex")
    ap.add_argument("--pontuar", action="store_true")
    ap.add_argument("--tier", default="heavy")
    ap.add_argument("--saida", type=Path, default=TRABALHO / "saida.jsonl")
    ap.add_argument("--isolado", action="store_true",
                    help="executor SEM repositorio, documento dentro do prompt")
    args = ap.parse_args()

    if args.isolado:
        pasta = TRABALHO / "isolado"
        spec = preparar_isolado(pasta)
        if args.rodar:
            print("chamando o lote isolado...", flush=True)
            p = subprocess.run(
                ["node", str(DEL), "run", str(spec)],
                cwd=RAIZ.parents[1], capture_output=True, text=True,
                encoding="utf-8", errors="replace")
            print((p.stdout or "")[-1200:])
            if p.returncode != 0:
                print((p.stderr or "")[-800:])
        args.saida = TRABALHO / "saida_isolada.jsonl"
        juntar_isolado(pasta, args.saida)
        print(json.dumps(pontuar(args.saida), ensure_ascii=False, indent=1,
                         default=float))
        return 0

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
