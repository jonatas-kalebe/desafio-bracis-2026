"""COBERTURA DA BASE: todo registro verificado, em várias formas e ruídos, mais
inventadas QUASE IGUAIS a referências reais.

A fase final do desafio cita a MESMA base congelada. Então, em vez de amostrar,
testa-se cada registro verificado (identidade lida do cabeçalho por subagentes nos
cegos v1–v4 e conferida por dígitos) em:

* formas: moldes oficiais (`gerar_cego.forma_juris`) e a gramática do neural;
* ruído: nenhum (N1), o do N2 oficial (nível 1) e extremo (nível 2);
* inventadas vizinhas, conferidas ausentes da base com `TextoBase` (independente
  da pipeline):
  - `um_digito`: o número do registro com um dígito trocado;
  - `troca_tribunal`: classe + número do registro, mas nomeando OUTRO tribunal
    logo depois (`Rcl 61.865` + ` do STJ`), em que o número não existe. A citação
    aponta uma decisão que não está na base.

Registros com o número repetido na base só aceitam os homônimos que são
DUPLICATAS (janela de identidade idêntica); decisões diferentes do mesmo processo
precisam ser desempatadas pela classe escrita.

Conjunto de DESENVOLVIMENTO (os mesmos registros dos cegos gastos): serve para
achar mecanismos que falham, não para estimar nota.

    python -m neural.cobertura --semente 20260929
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))
sys.path.insert(0, str(RAIZ / "dados_bracis"))

from neural import fabrica as F  # noqa: E402
from neural import gramatica as G  # noqa: E402

SAIDA = RAIZ / "dados_bracis" / "neural" / "cobertura"
TRIBUNAIS = ("STF", "STJ", "TST", "TSE", "STM")


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t or "")
    t = "".join(c for c in t if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"\s+", " ", t).strip()


def registros(GC, base, versoes=("v1", "v2", "v3", "v4")) -> list[dict]:
    todos: dict[int, dict] = {}
    for v in versoes:
        GC.configurar(v)
        s = json.loads((GC.TRAB / "sorteio.json").read_text(encoding="utf-8"))
        ok, _ = GC.validar_extracao(s, base)
        for a in ok:
            todos.setdefault(int(a["id"]), a)
    GC.configurar("v4")                    # forma livre: CNJ inventado mantém a estrutura
    return [todos[k] for k in sorted(todos)]


def aceitos(a: dict, doc2reg: dict) -> str:
    """O próprio id + homônimos INDISTINGUÍVEIS pela citação: mesmo número dos
    autos, mesma cadeia de classes e mesma UF (duplicatas da base, como a mesma
    APELAÇÃO Nº 7000845-22.2020.7.00.0000 com dois ids). O formato oficial do
    gabarito aceita um CONJUNTO de ids justamente para isso. Decisões diferentes
    do mesmo processo (outra cadeia) NÃO entram: a classe precisa desempatar."""
    eu = doc2reg[a["documento_id"]]
    ids = [int(a["id"])]
    for d in a.get("homonimos_na_base") or []:
        r = doc2reg.get(d)
        if r and r.principal == eu.principal and r.cadeia == eu.cadeia and r.uf == eu.uf:
            ids.append(r.id_canonico)
    return ":".join(str(i) for i in sorted(set(ids)))


def um_digito(rng: random.Random, numero: str, base) -> str | None:
    pos = [i for i, c in enumerate(numero) if c.isdigit()][1:]    # nunca o 1º dígito
    for _ in range(40):
        i = rng.choice(pos)
        novo = numero[:i] + str((int(numero[i]) + rng.randint(1, 9)) % 10) + numero[i + 1:]
        if base.ausente(novo):
            return novo
    return None


def tribunais_do_numero(numero: str, base, doc2trib: dict[str, str]) -> set[str]:
    return {doc2trib.get(d) for d in base.registros_com_numero_no_inicio(numero)} - {None}


def forma(rng: random.Random, a: dict, numero: str, GC) -> str:
    if rng.random() < 0.5:
        return GC.forma_juris(rng, a, numero, a.get("uf"))[0]
    return G.ident(rng, a["tribunal"], numero_fixo=numero,
                   classe=(a.get("classe_extenso") or a["sigla"], a["sigla"]), uf=a.get("uf"))["texto"]


def citacoes(rng: random.Random, a: dict, GC, base, doc2reg, doc2trib) -> list[dict]:
    ok_ids = aceitos(a, doc2reg)
    saida = []
    for nivel in (0, 0, 1, 1, 2):
        saida.append({"texto": forma(rng, a, a["numero"], GC), "familia": "IDENT", "laya": "COMPLETA",
                      "classe": "real", "id": ok_ids, "nivel": nivel, "fam": f"real_n{nivel}",
                      "registro": a["id"], "tribunal": a["tribunal"]})
    if (vizinho := um_digito(rng, a["numero"], base)):
        saida.append({"texto": forma(rng, a, vizinho, GC), "familia": "IDENT", "laya": "COMPLETA",
                      "classe": "inventada", "id": None, "nivel": rng.choice([0, 1]), "fam": "um_digito",
                      "registro": a["id"], "tribunal": a["tribunal"]})
    donos = tribunais_do_numero(a["numero"], base, doc2trib)
    if a["tribunal"] != "TST":            # o molde TST carrega o tribunal DENTRO do número
        outros = [t for t in TRIBUNAIS if t not in donos and t != a["tribunal"]]
        if outros:
            outro = rng.choice(outros)
            nome = outro if rng.random() < 0.6 else G.TRIBUNAIS[outro]
            s = f"{a['sigla']} nº {a['numero']}"
            saida.append({"texto": s, "sufixo": f" do {nome}", "familia": "IDENT", "laya": "COMPLETA",
                          "classe": "inventada", "id": None, "nivel": 0, "fam": "troca_tribunal",
                          "registro": a["id"], "tribunal": a["tribunal"]})
    return saida


def gerar(semente: int, versoes=("v1", "v2", "v3", "v4"), saida: Path = SAIDA, nome: str = "cobertura") -> Path:
    SAIDA = saida
    import gerar_cego as GC
    from caminhos import banco
    from indice_cabecalho import IndiceCanonico
    base = GC.TextoBase(GC.conectar())
    idx = IndiceCanonico(banco()).construir()
    doc2reg = dict(idx.registros)
    doc2trib = {r.documento_id: r.tribunal for r in idx.registros.values()}
    rng = random.Random(semente)
    regs = registros(GC, base, versoes)
    todas = [c for a in regs for c in citacoes(rng, a, GC, base, doc2reg, doc2trib)]
    rng.shuffle(todas)
    limpas = [c for c in todas if c["nivel"] == 0]
    ruidosas = [c for c in todas if c["nivel"] > 0]
    pecas = F.carreadores()["bench"]
    (SAIDA / "txt").mkdir(parents=True, exist_ok=True)
    for p in (SAIDA / "txt").glob("*.txt"):
        p.unlink()
    linhas, meta, k = [], [], 0
    for fila, nivel_doc in ((limpas, 0), (ruidosas, 1)):
        while fila:
            peca = pecas[k % len(pecas)]
            n = peca.count(F.MARCA)
            cits, fila[:] = fila[:n], fila[n:]
            while len(cits) < n:                       # completa com quase-citação
                cits.append({**G.quase(rng), "classe": None, "id": None, "nivel": nivel_doc, "fam": "quase"})
            texto, spans = F.montar(peca, cits, rng, nivel_doc)
            doc = f"cob_n{nivel_doc + 1}_{k:04d}"
            (SAIDA / "txt" / f"{doc}.txt").write_text(texto, encoding="utf-8", newline="")
            for j, s in enumerate(x for x in spans if x.get("classe")):
                cid = f"{doc}_c{j + 1:02d}"
                linhas.append({"nivel": nivel_doc + 1, "documento_id": doc, "citacao_id": cid,
                               "inicio": s["inicio"], "fim": s["fim"],
                               "trecho": texto[s["inicio"]:s["fim"]].replace("\n", "\\n"),
                               "tipo": "jurisprudencia", "classificacao": s["classe"],
                               "id_canonico": s["id"] or ""})
                meta.append({"citacao_id": cid, "familia": s["fam"], "registro": s["registro"],
                             "tribunal": s["tribunal"], "ruido": s["op"], "texto_limpo": s["texto_limpo"]})
            k += 1
    with (SAIDA / "goldenset.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    (SAIDA / "goldenset_meta.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in meta) + "\n", encoding="utf-8")
    (SAIDA / "MANIFESTO.json").write_text(json.dumps({
        "nome": nome, "versoes": list(versoes), "semente": semente, "registros": len(regs), "documentos": k,
        "citacoes": len(linhas), "familias": Counter(m["familia"] for m in meta),
        "uso": "DESENVOLVIMENTO (registros dos cegos gastos); não estima nota",
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [SAIDA / "goldenset.csv", *sorted((SAIDA / "txt").glob("*.txt"))]},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return SAIDA


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semente", type=int, default=20260929)
    ap.add_argument("--versoes", default="v1,v2,v3,v4", help="cegos cujos registros entram")
    ap.add_argument("--nome", default="cobertura", help="pasta em dados_bracis/neural/")
    a = ap.parse_args()
    p = gerar(a.semente, tuple(a.versoes.split(",")), SAIDA.parent / a.nome, a.nome)
    print(json.loads((p / "MANIFESTO.json").read_text(encoding="utf-8"))["familias"], "->", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
