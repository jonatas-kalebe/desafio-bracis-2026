"""Fábrica de documentos com citações rotuladas POR CONSTRUÇÃO (treino e benchs do braço neural).

Entrada:
* prosa-veículo escrita por subagentes Claude em `dados_bracis/neural/carreadores/lote_*.txt`,
  com `⟦X⟧` onde cabe uma citação e `{AUTOS}` no cabeçalho (distrator);
* a gramática (`gramatica.py`) para o TREINO — números sintéticos, nenhum registro da base;
* registros REAIS da base v2 (extraídos e conferidos nos cegos) para os BENCHS, onde
  `real`/`inventada` precisam de id verdadeiro.

Separação: cada peça-veículo vai para `treino` ou `bench` por hash do texto (80/20).
Os cegos v1–v3 e os 26 oficiais NÃO entram aqui.

    python -m neural.fabrica treino --n 6000            # dados_bracis/neural/treino.jsonl
    python -m neural.fabrica bench --nome bench_normal  --niveis 0,1 --n 60
    python -m neural.fabrica bench --nome bench_extremo --niveis 2   --n 60
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
DADOS = RAIZ / "dados_bracis" / "neural"
sys.path.insert(0, str(AQUI.parent))            # bracis/ -> `neural.*`
sys.path.insert(0, str(AQUI.parent / "solucao"))

from neural import gramatica as G  # noqa: E402
from neural import ruido as R  # noqa: E402

MARCA = "⟦X⟧"
_PROIBIDO = re.compile(r"S[uú]mula|\bart\.|\bartigo\b|\bLei\s+n|\bREsp\b|\bHC\b|\bRel\.", re.I)


# ------------------------------------------------------------------ carreadores

def carreadores() -> dict[str, list[str]]:
    """{'treino': [...], 'bench': [...]} — peças válidas, separadas por hash."""
    saida = {"treino": [], "bench": []}
    for p in sorted((DADOS / "carreadores").glob("lote_*.txt")):
        for peca in re.split(r"^\s*=====\s*$", p.read_text(encoding="utf-8"), flags=re.M):
            peca = peca.strip()
            if peca.count(MARCA) < 3:
                continue
            fora = peca.replace(MARCA, " ").replace("{AUTOS}", " ")
            if _PROIBIDO.search(fora) or "⟦" in fora or "⟧" in fora:
                continue
            h = int(hashlib.sha256(peca.encode()).hexdigest(), 16) % 5
            saida["bench" if h == 0 else "treino"].append(peca)
    return saida


# ------------------------------------------------------------------ montagem

def _cnj_autos(rng: random.Random) -> str:
    return (f"{rng.randint(0, 9999999):07d}-{rng.randint(10, 99)}.{rng.randint(2010, 2026)}."
            f"{rng.choice('5678')}.{rng.randint(1, 27):02d}.{rng.randint(1, 9999):04d}")


def montar(peca: str, citacoes: list[dict], rng: random.Random, nivel: int,
           p_extremo: float = 0.8) -> tuple[str, list[dict]]:
    """Troca cada ⟦X⟧ por uma citação (em ordem) e aplica o ruído do nível.

    Devolve o texto e os spans {inicio, fim, familia, laya, ...} de TODAS as
    inserções (inclusive as quase-citações, família O, que o treino usa como
    negativo e o gabarito de bench omite)."""
    partes = re.split(r"(⟦X⟧|\{AUTOS\})", peca)
    it = iter(citacoes)
    texto, spans = "", []
    colar_prox = False
    for parte in partes:
        if parte == "{AUTOS}":
            texto += _cnj_autos(rng)
            continue
        if parte != MARCA:
            seg = parte
            if nivel >= 1:
                seg = R.ocr_prosa(rng, seg, 1 / 170 if nivel == 1 else 1 / 60)
            if colar_prox:
                seg = seg.lstrip(" ")
                colar_prox = False
            texto += seg
            continue
        c = next(it)
        s, op = c["texto"], None
        nv = c.get("nivel", nivel)                       # a citação pode ter nível próprio
        if c.get("ruido_numero"):
            s, op = R.ruido_no_numero(rng, s, c["corte"])
        elif nv == 1:
            s, op = R.nivel1_citacao(rng, s)
        elif nv == 2 and (rng.random() < p_extremo or "nivel" in c):
            s, op = R.nivel2_citacao(rng, s)
            if "colar" in op and rng.random() < 0.5:       # cola também ao texto em volta
                texto = texto.rstrip(" ")
                colar_prox = True
        elif nv == 2:
            s, op = R.nivel1_citacao(rng, s)
        spans.append({**{k: v for k, v in c.items() if k != "texto"},
                      "inicio": len(texto), "fim": len(texto) + len(s), "op": op,
                      "texto_limpo": c["texto"]})
        texto += s
        if c.get("sufixo"):                  # fica FORA do span (`Rcl 61.865` + ` do STJ`)
            texto += c["sufixo"]
    if nivel == 2 and rng.random() < 0.4:
        texto = R.quebrar_linhas(texto, rng.randint(35, 70), rng, jitter=4)   # layout em colunas
    elif rng.random() < 0.7:
        texto = R.quebrar_linhas(texto, 100, rng)
    return texto, spans


# ------------------------------------------------------------------ treino

def _ruido_v34(rng: random.Random, c: dict) -> dict:
    """Uma família do ruido_v3/v4 (PDF, OCR por CER, HTML, Markdown…) na citação;
    ela vai para `montar` com nível 0 (o ruído é SÓ o da família)."""
    from neural import ruido_v3 as R3, ruido_v4 as R4
    familias = {**R3.FAMILIAS, **R4.FAMILIAS}
    fam = rng.choice(sorted(familias))
    texto, op = familias[fam](rng, c["texto"])
    if fam == "nota":                                  # a chamada de nota fica FORA do span
        return {**c, "sufixo": texto[len(c["texto"]):], "nivel": 0, "op_v34": op}
    return {**c, "texto": texto, "nivel": 0, "op_v34": op}


def gerar_treino(n: int, semente: int, pesos_nivel=(0.25, 0.40, 0.35),
                 p_so_regras: float = 0.12, p_ruido_numero: float = 0.5,
                 p_catalogo: float = 0.0, p_v34: float = 0.0) -> list[dict]:
    """`p_so_regras`: julgados com classe só-regras (ver gramatica.SO_REGRAS); nos
    documentos de nível 2, `p_ruido_numero` deles levam ruído extremo SÓ no número
    — a regra marca a classe e o começo, a cabeça A aprende a estender a marca.
    `p_catalogo` (v4): julgados com classe do CATÁLOGO da base; `p_v34` (v4):
    citações com uma família de degradação do ruido_v3/v4."""
    rng = random.Random(semente)
    pecas = carreadores()["treino"]
    docs = []
    for k in range(n):
        peca = rng.choice(pecas)
        nivel = rng.choices((0, 1, 2), weights=pesos_nivel)[0]
        cits = [G.aleatoria(rng, p_so_regras, p_catalogo) for _ in range(peca.count(MARCA))]
        for j, c in enumerate(cits):
            if c.get("so_regras") and nivel == 2 and rng.random() < p_ruido_numero:
                c["ruido_numero"] = True
            elif p_v34 and c["familia"] != "O" and rng.random() < p_v34:
                cits[j] = _ruido_v34(rng, c)
        texto, spans = montar(peca, cits, rng, nivel)
        docs.append({"doc_id": f"treino_{semente}_{k:05d}", "nivel": nivel, "texto": texto, "spans": spans})
    return docs


# ------------------------------------------------------------------ bench (registros reais)

def _pools_reais():
    """Registros reais conferidos (extrações dos cegos v1–v3) + normativos conferidos."""
    sys.path.insert(0, str(RAIZ / "dados_bracis"))
    import gerar_cego as GC
    base = GC.TextoBase(GC.conectar())
    acordaos, normas = [], []
    vistos = set()
    for v in ("v1", "v2", "v3"):
        GC.configurar(v)
        sorteio = json.loads((GC.TRAB / "sorteio.json").read_text(encoding="utf-8"))
        ok, _ = GC.validar_extracao(sorteio, base)
        for a in ok:
            if a["documento_id"] not in vistos:
                vistos.add(a["documento_id"])
                acordaos.append(a)
        if not normas:
            normas = GC.validar_normativos(sorteio)
    GC.configurar("v3")        # MODO != molde -> fabricar_numero preserva a estrutura do CNJ
    GC.AQUI = RAIZ / "dados_bracis" / "neural"
    return GC, base, acordaos, normas


def _cit_padrao(rng: random.Random, P: dict) -> dict:
    """Citação do bench padrão (formas da gramática, registros reais). A ordem das
    chamadas ao `rng` é a mesma de sempre: os benchs normal/extremo se reproduzem."""
    GC, base, acordaos, reais = P["GC"], P["base"], P["acordaos"], P["reais"]
    r = rng.random()
    if r < 0.30:
        a = rng.choice(reais)
        c = G.ident(rng, a["tribunal"], numero_fixo=a["numero"],
                    classe=(a.get("classe_extenso") or a["sigla"], a["sigla"]), uf=a.get("uf"))
        c.update(classe="real", id=str(a["id"]))
    elif r < 0.50:
        m = rng.choice(acordaos)
        num = GC.fabricar_numero(rng, m["numero"], base)
        c = G.ident(rng, m["tribunal"], numero_fixo=num,
                    classe=(m.get("classe_extenso") or m["sigla"], m["sigla"]), uf=m.get("uf"))
        c.update(classe="inventada", id=None)
    elif r < 0.60:
        d = rng.choice(P["dispositivos"])
        c = G.norma(rng, artigo=int(d["artigo"]), lei=d["lei"])
        c.update(classe="real", id=str(d["id"]))
    elif r < 0.64:
        d = rng.choice(P["sumulas"])
        c = G.norma(rng, sumula=(d["tribunal"], int(d["numero"]), bool(d["vinculante"])))
        c.update(classe="real", id=str(d["id"]))
    elif r < 0.72:
        sig, nomes, ultimo = rng.choice([l for l in G.LEIS if l[0] in
                                         ("CF", "CPC", "CDC", "CLT", "CE", "CC", "CPP", "CPM", "LC64")])
        c = G.norma(rng, artigo=rng.randint(ultimo + 8, ultimo + 260), lei=sig)
        c.update(classe="inventada", id=None)
    elif r < 0.76:
        t = rng.choice(list(G.SUMULA_ULTIMA))
        c = G.norma(rng, sumula=(t, rng.randint(G.SUMULA_ULTIMA[t] + 8, G.SUMULA_ULTIMA[t] + 250),
                                 t == "SV"))
        c.update(classe="inventada", id=None)
    elif r < 0.92:
        c = _generica_real(rng, P)
    else:
        c = G.quase(rng)
        c.update(classe=None, id=None)
    return c


def _generica_real(rng: random.Random, P: dict) -> dict:
    a = rng.choice(P["acordaos"])
    c = G.generica(rng, tribunal=a["tribunal"], ano=a["ano"], relator=P["GC"]._relator(a["relator"]))
    c.update(classe="incompleta", id=None)
    return c


def _cit_so_regras(rng: random.Random, P: dict) -> dict:
    """Julgado com classe só-regras e número de registro real (60%) ou fabricado."""
    if rng.random() < 0.6:
        a = rng.choice(P["reais_so_regras"])
        c = G.ident_so_regras(rng, a["tribunal"], numero_fixo=a["numero"], uf=a.get("uf"))
        c.update(classe="real", id=str(a["id"]))
    else:
        m = rng.choice(P["acordaos_so_regras"])
        num = P["GC"].fabricar_numero(rng, m["numero"], P["base"])
        c = G.ident_so_regras(rng, m["tribunal"], numero_fixo=num, uf=m.get("uf"))
        c.update(classe="inventada", id=None)
    return c


#: Bench SÓ O CONJUNTO: cada documento tem pelo menos uma citação que só a regra
#: acha (classe só-regras, OCR leve) e uma que só o neural lê (OCR extremo). E
#: `RN` junta as duas dificuldades NUMA citação: classe só-regras + número
#: destruído — a regra marca o começo, a cabeça A estende, a Laya confirma.
TIPOS_CONJUNTO = (("R", 0.25), ("RN", 0.20), ("N", 0.30), ("G", 0.15), ("Q", 0.10))


def _cit_conjunto(rng: random.Random, P: dict, j: int) -> dict:
    tipo = "R" if j == 0 else "N" if j == 1 else rng.choices(
        [t for t, _ in TIPOS_CONJUNTO], weights=[w for _, w in TIPOS_CONJUNTO])[0]
    if tipo in ("R", "RN"):
        c = _cit_so_regras(rng, P)
        c["nivel"] = 1
        if tipo == "RN":
            c["ruido_numero"] = True
    elif tipo == "N":
        c = _cit_padrao(rng, P)
        while c["classe"] in (None, "incompleta"):
            c = _cit_padrao(rng, P)
        c["nivel"] = 2
    elif tipo == "G":
        c = _generica_real(rng, P)
        c["nivel"] = rng.choice([1, 2])
    else:
        c = G.quase(rng)
        c.update(classe=None, id=None, nivel=1)
    c["tipo_conjunto"] = tipo
    return c


def gerar_bench(nome: str, niveis: list[int], n: int, semente: int, conjunto: bool = False) -> Path:
    GC, base, acordaos, normas = _pools_reais()
    P = {"GC": GC, "base": base, "acordaos": acordaos,
         "reais": [a for a in acordaos if not a["homonimos_na_base"]],
         "dispositivos": [x for x in normas if x["natureza"] == "dispositivo"],
         "sumulas": [x for x in normas if x["natureza"] == "sumula"]}
    P["reais_so_regras"] = [a for a in P["reais"] if a["tribunal"] in G.SO_REGRAS]
    P["acordaos_so_regras"] = [a for a in acordaos if a["tribunal"] in G.SO_REGRAS]
    rng = random.Random(semente)
    pecas = carreadores()["bench"]
    saida = DADOS / nome
    (saida / "txt").mkdir(parents=True, exist_ok=True)
    for p in (saida / "txt").glob("*.txt"):
        p.unlink()
    linhas, meta = [], []
    for k in range(n):
        peca = pecas[k % len(pecas)]
        nivel = niveis[k % len(niveis)]
        if conjunto:
            cits = [_cit_conjunto(rng, P, j) for j in range(peca.count(MARCA))]
        else:
            cits = [_cit_padrao(rng, P) for _ in range(peca.count(MARCA))]
        texto, spans = montar(peca, cits, rng, nivel)
        doc = f"{nome}_{k:03d}"
        (saida / "txt" / f"{doc}.txt").write_text(texto, encoding="utf-8", newline="")
        nv = 2 if conjunto or nivel > 0 else 1
        for j, s in enumerate(x for x in spans if x.get("classe")):
            cid = f"{doc}_c{j + 1:02d}"
            linhas.append({"nivel": nv, "documento_id": doc, "citacao_id": cid, "inicio": s["inicio"],
                           "fim": s["fim"], "trecho": texto[s["inicio"]:s["fim"]].replace("\n", "\\n"),
                           "tipo": "lei" if s["familia"] == "NORMA" else "jurisprudencia",
                           "classificacao": s["classe"], "id_canonico": s["id"] or ""})
            meta.append({"citacao_id": cid, "forma": f"{s['familia']}:{s['classe']}", "ruido": s["op"],
                         "tipo_conjunto": s.get("tipo_conjunto"), "origem": "bench",
                         "texto_limpo": s["texto_limpo"]})
    with (saida / "goldenset.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    (saida / "goldenset_meta.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in meta) + "\n", encoding="utf-8")
    (saida / "MANIFESTO.json").write_text(json.dumps({
        "nome": nome, "semente": semente, "niveis": niveis, "documentos": n, "citacoes": len(linhas),
        "conjunto": conjunto, "tipos_conjunto": dict(TIPOS_CONJUNTO) if conjunto else None,
        "pecas_bench": len(pecas),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [saida / "goldenset.csv", *sorted((saida / "txt").glob("*.txt"))]},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return saida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modo", choices=["treino", "bench", "carreadores"])
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--semente", type=int, default=20260926)
    ap.add_argument("--nome", default="bench_normal")
    ap.add_argument("--niveis", default="0,1")
    ap.add_argument("--saida", default="treino.jsonl", help="treino: arquivo em dados_bracis/neural/")
    ap.add_argument("--p-so-regras", type=float, default=0.12)
    ap.add_argument("--conjunto", action="store_true", help="bench SÓ O CONJUNTO (tipos R/RN/N/G/Q)")
    ap.add_argument("--p-catalogo", type=float, default=0.0, help="treino v4: classes do catálogo da base")
    ap.add_argument("--p-v34", type=float, default=0.0, help="treino v4: famílias do ruido_v3/v4")
    a = ap.parse_args()
    if a.modo == "carreadores":
        c = carreadores()
        print({k: len(v) for k, v in c.items()})
        return 0
    if a.modo == "treino":
        docs = gerar_treino(a.n, a.semente, p_so_regras=a.p_so_regras,
                            p_catalogo=a.p_catalogo, p_v34=a.p_v34)
        out = DADOS / a.saida
        out.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8")
        from collections import Counter
        print(out, len(docs), Counter(s["familia"] for d in docs for s in d["spans"]),
              Counter(s.get("op") for d in docs for s in d["spans"] if s.get("so_regras")).most_common(4))
        return 0
    p = gerar_bench(a.nome, [int(x) for x in a.niveis.split(",")], a.n, a.semente, conjunto=a.conjunto)
    print("bench em", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
