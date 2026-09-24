"""Pipeline de submissão: regras → borda → índice canônico → confiança por rota → dedup.

ORIGEM
------
Porte determinístico de ``scratch_executar_pipeline_bracis.py`` (arquivo que
produziu o 1,0837 de 22/09/2026 e nunca esteve no git). Diferenças deliberadas,
todas medidas em 23/09/2026:

* **Sem Laya e sem detector neural.** Na metade de ajuste a Laya não podou
  nenhuma proposta e desligar o filtro dela deu o mesmo score; o detector V1 e
  o especialista de bordas não tiveram nenhuma proposta aceita pela fusão
  ancorada. Tirá-los torna a submissão CPU-only, determinística e reproduzível
  sem pesos. A pesquisa neural continua em ``experimentos/bracis_pipeline_neural.py``.
* **Família sem teste de substring.** O scratch tratava como normativo todo
  trecho que contivesse ``"lei"`` ou ``"art"`` — o que pega "Recurso Especial
  El*ei*toral" e "Rel. Min. M*art*ins" e os manda para `inventada`.
* **Rota ambígua mantém a confiança conservadora** (o scratch dava 0,98 a
  ``norma:*:ambigua`` e a ambíguos que a Laya chamava de INCOMPLETA).

CONFIANÇA
---------
A confiança estima P(predição integral correta: span + classe + id). As rotas
estruturais recebem 0,98 — o valor que a regra de Brier recompensa quando a
taxa de acerto da rota é ≥ 0,98. O VALOR ainda precisa ser reestimado no
conjunto cego (``dados_bracis/cego_v1``); o do piloto sintético era circular.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import extrair as _extrair  # noqa: E402  (RX_GENERICA lido na hora da chamada)
import normativos  # noqa: E402
from classificar import classificar  # noqa: E402
from extrair import Span, extrair  # noqa: E402
from indice_cabecalho import IndiceCanonico  # noqa: E402
from layout import normalizar  # noqa: E402

#: SNAP: confiança alta vai a 1,0. A métrica soma (confiança − y)² sobre os pares
#: casados, SEM corte (`kaggle_metric._acumular_documento`): só confiança 1,0 em
#: acerto zera o termo e dá o bônus inteiro (teto 1,1; com 0,98 era 1,09996).
#: Conta do risco por par: acerto ganha 0,0004 − 0 = 0,0004; erro custa
#: 1 − 0,9604 = 0,0396. Empata com 99% de acerto na rota — as rotas que recebem
#: o snap acertam 100% em todos os conjuntos medidos. Mesmo errando, a diferença
#: no score é da ordem de 1e-4: o F1 é que decide, não a confiança.
CONFIANCA_QUASE_CERTA = 1.0
LIMIAR_SNAP = 0.95


def confianca_final(dec) -> float:
    """Confiança da predição final, por rota do classificador (com snap)."""
    c = _confianca_rota(dec)
    return 1.0 if c >= LIMIAR_SNAP else c


def _confianca_rota(dec) -> float:
    if dec.rota == "numero:ambiguo" or dec.rota.endswith(":ambigua"):
        return round(dec.confianca, 4)          # ambígua: conservadora, sempre
    if dec.rota in {"numero:unico", "numero:sem_alvo"}:
        return CONFIANCA_QUASE_CERTA
    if dec.rota.startswith("norma:"):
        return CONFIANCA_QUASE_CERTA
    if dec.classificacao == "incompleta":
        return CONFIANCA_QUASE_CERTA
    return round(dec.confianca, 4)


def limpar_span(texto: str, inicio: int, fim: int) -> tuple[int, int, str]:
    """Remove espaço e pontuação solta das bordas (o gabarito não os inclui)."""
    while inicio < fim and texto[inicio].isspace():
        inicio += 1
    while fim > inicio and texto[fim - 1].isspace():
        fim -= 1
    while fim > inicio and texto[fim - 1] in ".,;:)":
        if texto[fim - 1] == ")" and "(" in texto[inicio:fim]:
            break
        fim -= 1
    while inicio < fim and texto[inicio] in ".,;:([]":
        inicio += 1
    return inicio, fim, texto[inicio:fim]


def familia_de(familia_extrator: str, trecho: str) -> str:
    if familia_extrator == "generica" or _extrair.RX_GENERICA.search(trecho):
        return "generica"
    if familia_extrator == "normativa" or normativos.parece_normativo(trecho):
        return "normativa"
    return "identificada"


def decidir(texto: str, span: Span, indice: IndiceCanonico) -> dict | None:
    inicio, fim, trecho = limpar_span(texto, span.inicio, span.fim)
    if len(trecho.strip()) < 2:
        return None
    # Classifica pela forma canônica (sem ruído de layout) — a mesma do braço
    # neural; o span entregue continua sendo o do texto original.
    canon = normalizar(trecho)
    fam = familia_de(span.familia, canon)
    dec = classificar(Span(inicio, fim, canon, fam), indice, texto)
    if dec.classificacao == "real" and dec.id_canonico is not None:
        classe, id_canonico = "real", dec.id_canonico
    elif fam == "generica" or dec.classificacao == "incompleta":
        classe, id_canonico = "incompleta", None
    else:
        classe, id_canonico = "inventada", None
    tipo = dec.tipo or ("lei" if fam == "normativa" else "jurisprudencia")
    return {"inicio": inicio, "fim": fim, "trecho": trecho, "tipo": tipo,
            "classificacao": classe, "id_canonico": id_canonico,
            "confianca": confianca_final(dec), "rota": dec.rota}


def deduplicar(decisoes: list[dict]) -> list[dict]:
    """Nenhum par pode se sobrepor com IoU ≥ 0,5 (a métrica rejeita a submissão).

    Prioridade: `real` com id, depois confiança, depois extensão do trecho.
    Colisão: IoU ≥ 0,35 ou 50% do menor span contido no outro.
    """
    def prioridade(d):
        return (1.0 if d["classificacao"] == "real" and d["id_canonico"] is not None else 0.0,
                float(d.get("confianca") or 0.5), d["fim"] - d["inicio"])

    escolhidos: list[dict] = []
    for d in sorted(decisoes, key=prioridade, reverse=True):
        colide = False
        for e in escolhidos:
            inter = max(0, min(d["fim"], e["fim"]) - max(d["inicio"], e["inicio"]))
            uniao = (d["fim"] - d["inicio"]) + (e["fim"] - e["inicio"]) - inter
            menor = min(d["fim"] - d["inicio"], e["fim"] - e["inicio"])
            if (uniao and inter / uniao >= 0.35) or (menor and inter / menor >= 0.50):
                colide = True
                break
        if not colide:
            escolhidos.append(d)
    return sorted(escolhidos, key=lambda x: x["inicio"])


def prever_texto(texto: str, indice: IndiceCanonico) -> list[dict]:
    """Predições para um texto arbitrário. Não lê gabarito nem partição."""
    decisoes = [d for s in extrair(texto) if (d := decidir(texto, s, indice))]
    return deduplicar(decisoes)


# --------------------------------------------------------------------- medição

def celula_submissao(predicoes: list[dict]) -> str:
    partes = [f"{d['inicio']},{d['fim']},{d['classificacao']},"
              f"{d['id_canonico'] if d['id_canonico'] is not None else '-'},"
              f"{d['confianca']:.4f}" for d in predicoes]
    return "|".join(partes)


def medir(predicoes_por_doc: dict[str, list[dict]], docs: list[str],
          raiz: Path | None = None) -> dict:
    """Métrica OFICIAL (kaggle_metric) sobre `docs`, contra o gabarito de `raiz`
    (padrão: a release vigente; `dados_bracis/cego_v1` para a avaliação cega)."""
    import pandas as pd

    from caminhos import metrica
    from gabarito import carregar
    km = metrica()
    ouro: dict[str, list] = {d: [] for d in docs}
    nivel: dict[str, int] = {}
    for c in carregar(raiz):
        if c.documento_id in ouro:
            ouro[c.documento_id].append(c)
            nivel[c.documento_id] = c.nivel
    sol, sub = [], []
    for doc in sorted(ouro):
        cel = "|".join(f"{c.inicio},{c.fim},{c.classificacao},{c.id_canonico or '-'}"
                       for c in sorted(ouro[doc], key=lambda x: x.inicio))
        nv = nivel.get(doc) or (2 if "_n2_" in doc else 1)
        sol.append((doc, nv, cel or "-"))
        sub.append((doc, celula_submissao(predicoes_por_doc.get(doc, [])) or "-"))
    return km.avaliar(pd.DataFrame(sol, columns=["documento_id", "nivel", "citacoes"]),
                      pd.DataFrame(sub, columns=["documento_id", "citacoes"]))


def resumo(m: dict) -> dict:
    return {"score_final": round(m["score_final"], 6),
            **{f"N{n}": {"score": round(r["score"], 6), "macro_f1": round(r["macro_f1"], 4),
                        "f1": {c: round(v, 4) for c, v in r["f1_por_classe"].items()},
                        "tau": r["tau"], "bonus": round(r["b"], 5)}
               for n, r in m["niveis"].items()}}


def main() -> int:
    from caminhos import banco, raiz_dados
    from gabarito import documentos, texto_do_documento
    from particao import documentos_da_parte
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parte", choices=["ajuste", "lacrado", "todos"], default="todos",
                    help="o lacrado foi declarado GASTO em 23/09/2026 (ver README)")
    ap.add_argument("--json", type=Path, help="grava as métricas neste arquivo")
    a = ap.parse_args()
    indice = IndiceCanonico(banco()).construir()
    docs = documentos() if a.parte == "todos" else sorted(documentos_da_parte(a.parte))
    pred = {d: prever_texto(texto_do_documento(d), indice) for d in docs}
    saida = {"dados": str(raiz_dados()), "registros_base": len(indice.registros), "parte": a.parte,
             "metrica": resumo(medir(pred, docs))}
    if a.parte == "todos":
        for parte in ("ajuste", "lacrado"):
            sub = sorted(documentos_da_parte(parte))
            saida[f"metrica_{parte}"] = resumo(medir({d: pred[d] for d in sub}, sub))
    print(json.dumps(saida, ensure_ascii=False, indent=2))
    if a.json:
        a.json.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
