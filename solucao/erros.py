"""Onde o score se perde — por citação, e agora também por **causa**.

    python -m solucao.erros                          # o relatório por citação
    python -m solucao.erros --clusters --parte ajuste
    python -m solucao.erros --clusters --ouro-maquina legal-bert-ptbr__r1_v1__dev

DUAS PERGUNTAS, DOIS MODOS
--------------------------
O relatório por citação lista quem derrubou o número, uma linha por citação. É
útil para depurar e inútil para decidir: 96 linhas não dizem se o problema é
grafia, taxonomia ou fronteira.

O modo `--clusters` agrupa as citações por **causa observável** e mede
`RULES`, `TRANSFORMER` e `UNION` dentro de cada grupo. É a tabela que responde
"onde cada braço serve", que é a pergunta que decide o que construir a seguir.

AS TREZE CATEGORIAS SÃO MULTIRRÓTULO, E ISSO É DE PROPÓSITO
------------------------------------------------------------
`Súmula 935\\ndo STF` é ao mesmo tempo `espaco` (tem quebra de linha no meio),
`abreviacao_tribunal` (`STF`) e `lei_x_caso` (as regras a chamam de lei, o
anotador de jurisprudência). Forçar uma categoria por citação obrigaria a
escolher qual das três causou o erro — que é exatamente o que não se sabe, e é
por isso que a tabela existe. As colunas somam mais que o total, e a linha
`TOTAL` diz qual é o total de verdade.

`sem_categoria` existe para que a soma feche: se ela for grande, os
detectores estão cegos para o que importa e a tabela não pode ser lida.

CONTRA QUE OURO — A INVERSÃO DE D-25 É O MOTIVO DESTE MÓDULO TER DOIS CORPUS
-----------------------------------------------------------------------------
Contra ouro **humano** (BRACIS) as regras fazem 0,9271 e o transformer 0,6354.
Contra ouro de **máquina** (dev do `r1_v1`) as posições se invertem: 0,2402 e
0,9469. A inversão não é um mistério a explicar — 62,8% do ouro de máquina foi
escrito pelo próprio motor de regras, então medir o transformer contra ele mede
concordância com o professor.

A tabela de clusters é rodada nos dois, com as **mesmas** treze categorias,
justamente para que a inversão apareça categoria a categoria em vez de ficar
escondida num agregado. Toda linha carrega a coluna `corpus`, e nenhuma
conclusão sobre "qual é melhor" pode ser escrita sem ela.

REGRA 0
-------
A metade LACRADA do BRACIS não entra: `--parte` só aceita `ajuste`. Do lado de
máquina, caches de partição humana (`HumanDEV`, `HumanTEST`) são recusados por
inteiro — não há anotação humana terminada, então lá não existe métrica, só
cache.

O CRITÉRIO DE ACERTO NÃO É O MESMO NOS DOIS CORPUS, E ISSO ESTÁ DECLARADO
--------------------------------------------------------------------------
No BRACIS, "achou" é IoU >= 0,5 **com o tipo batendo**, que é a métrica do
desafio. No ouro de máquina é IoU >= 0,5 **sem exigir rótulo**: as regras e o
student falam vocabulários que só coincidem depois da conversão para a
ontologia v1, e exigir igualdade de rótulo mediria a conversão. O critério
mais frouxo é o conservador aqui — ele só pode **melhorar** o lado das
regras, que é o lado que sai mal nesse corpus.

Isso desloca o total do dev de máquina de 0,2402 (D-25, sobreposição de
máscara) para 0,2374 (aqui, IoU >= 0,5). São medidas diferentes da mesma
coisa, e a diferença de 0,003 é o preço de exigir meia sobreposição em vez de
um caractere. O transformer sai 0,9302 contra 0,9469 pelo mesmo motivo.

DOIS ZEROS SÃO ESTRUTURAIS, NÃO SÃO RESULTADO
----------------------------------------------
`lei_x_caso` dá zero no dev de máquina porque o ouro **de máquina** só contém
referência externa mascarável: `LAW` não está lá, então não existe a
discordância lei × caso para medir. E `enumeracao` dá zero no BRACIS porque os
acórdãos sintéticos nunca põem duas citações a menos de 40 caracteres uma da
outra — no dev de máquina ela cobre 58% do ouro.

`subtoken_quebrado` dá zero no dev de máquina, e esse zero **é** resultado: o
estilhaço de D-21 é efeito de domínio, não propriedade do decodificador. Sobre
documento parecido com o treino, os spans do argmax saem inteiros.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

AQUI = Path(__file__).resolve().parent
DESAFIO = AQUI.parent
RAIZ = DESAFIO.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(DESAFIO))
sys.path.insert(0, str(RAIZ))

LOGS = RAIZ / "derivado" / "tagger" / "logs"

SISTEMAS = ("RULES", "TRANSFORMER", "UNION")


# ---------------------------------------------------------------------------
# Os treze detectores de causa
# ---------------------------------------------------------------------------

RX_DIGITO = re.compile(r"\d")

#: Numeração única do CNJ. Grafia regular e verificável — é a forma em que uma
#: regra tem vantagem estrutural sobre um modelo.
RX_CNJ = re.compile(r"\d{7}-?\d{2}\.?\d{4}\.?\d\.?\d{2}\.?\d{4}")

#: Classe processual, em duas metades — e **divergindo de propósito** do
#: `RX_CLASSE` de `tagger/avaliacao/ensemble.py`, que tem dois defeitos:
#:
#: 1. `a?g?r?e?sp` deixa **todas** as letras do prefixo opcionais, então ele
#:    casa o `sp` nu. Toda citação terminada em `/SP` é contada como classe
#:    processual, e a categoria vira ruído com 40% de ocupação.
#: 2. `re.I` sobre siglas de duas letras casa `ai`, `cc`, `re` e `ss` do texto
#:    corrido — em português são palavra comum, não sigla.
#:
#: Aqui as siglas longas casam sem olhar caixa, e as curtas só em CAIXA ALTA.
_RX_CLASSE_LONGA = re.compile(
    r"\b(agresp|aresp|eresp|resp|agrg|agint|edcl|rhc|rms|roms|rcl|adpf|"
    r"adins?|adc|airr|aco|inq|sta|apela[cç][aã]o|agravo|embargos|recurso|"
    r"habeas)\b", re.I)
_RX_CLASSE_CURTA = re.compile(r"\b(RE|ARE|AI|CC|MS|MI|HC|AP|SS|RR|PET|ADI)\b")


def tem_classe_processual(t: str) -> bool:
    return bool(_RX_CLASSE_LONGA.search(t) or _RX_CLASSE_CURTA.search(t))

#: Sigla de tribunal. A sigla é o que quebra: `TJ-DF`, `TJDFT` e `TJ/DF` são o
#: mesmo tribunal com três grafias, e nenhuma delas é o nome por extenso.
RX_TRIBUNAL = re.compile(
    r"\b(STF|STJ|STM|TSE|TST|TCU|TNU|CNJ|TJ[\-/]?[A-Z]{2,3}|TJ[A-Z]{2,3}|"
    r"TRF[\s\-/]?\d|TRT[\s\-/]?\d{1,2}|TRE[\s\-/]?[A-Z]{2})\b")

#: Ficha bibliográfica em volta da citação.
RX_METADADO = re.compile(
    r"\b(rel\.|relator[a]?|min\.|ministr[oa]|des\.|desembargador|dje|dj\b|"
    r"julgad[oa] em|j\.\s*\d|\d[ªa]\s+turma|se[cçã][aã]o|[oó]rg[aã]o "
    r"julgador|plen[aá]rio|publicad[oa]|unânime|maioria)", re.I)

#: Súmula — a forma em que a discordância taxonômica deste projeto se
#: concentra (ver `uniao.diagnostico_sumula`).
RX_SUMULA = re.compile(r"s[uú]m(?:ula|\.)", re.I)

#: Marcos que separam cabeçalho de corpo. Antes do primeiro deles, o número
#: que aparece é quase sempre o do próprio processo.
RX_MARCO = re.compile(
    r"\b(EMENTA|AC[OÓ]RD[AÃ]O|RELAT[OÓ]RIO|VOTO|DECIS[AÃ]O)\b")

#: Dano de digitalização. Cada alternativa é uma assinatura distinta: letra
#: presa dentro de palavra com dígito, `l`/`I`/`O` no lugar de algarismo,
#: barra vertical de coluna, letras isoladas por espaço, entulho de pontuação.
RX_OCR = re.compile(
    r"[A-Za-zÀ-ÿ]\d[A-Za-zÀ-ÿ]"
    r"|\d[lIO]\d"
    r"|[|¦□■]"
    r"|\b[A-ZÀ-Ý](?:\s[A-ZÀ-Ý]){3,}\b"
    r"|[^\w\s]{4,}")

#: Espaçamento anômalo **dentro** do span: quebra de linha ou espaço duplo.
#: É o que faz uma regex ancorada em ` ` perder `Súmula 935\ndo STF`.
RX_ESPACO = re.compile(r"\n|[ \t]{2,}")

#: Quantos caracteres separam duas citações para que contem como enumeração.
#: 40 é o comprimento de `, e o Recurso Especial nº ` com folga: mais que isso
#: já cabe uma oração, e aí não é lista.
JANELA_ENUMERACAO = 40

#: Cabeçalho, quando o documento não traz nenhum marco.
FRACAO_CABECALHO = 0.15

CATEGORIAS = (
    "subtoken_quebrado", "incompleta_generica", "ocr",
    "alias_classe_processual", "cnj", "abreviacao_tribunal",
    "source_x_external", "lei_x_caso", "metadado", "enumeracao",
    "cabecalho", "espaco", "mencao_duplicada",
)


@dataclass
class Ficha:
    """Tudo que um detector de categoria pode olhar. Sem modelo, sem gabarito
    de outro sistema — só o texto, a posição e o que os detectores emitiram.
    """

    doc: str
    texto: str
    inicio: int
    fim: int
    trecho: str
    tipo_de_ouro: str | None = None
    classe_de_ouro: str = ""
    #: `(inicio, fim)` das outras citações de ouro do mesmo documento.
    vizinhos: list[tuple[int, int]] = field(default_factory=list)
    #: `(inicio, fim)` dos spans do transformer **antes** do alinhamento.
    crus: list[tuple[int, int]] = field(default_factory=list)
    #: Os `tipo` que qualquer detector atribuiu a esta região (IoU >= 0,5).
    tipos_previstos: set[str] = field(default_factory=set)


def _corte_do_cabecalho(texto: str) -> int:
    m = RX_MARCO.search(texto)
    return m.start() if m else int(len(texto) * FRACAO_CABECALHO)


def _maior_corrida_de_digitos(s: str) -> str:
    corridas = re.findall(r"\d[\d.\-/]{4,}\d", s)
    return max(corridas, key=len, default="")


def _so_digitos(s: str) -> str:
    return re.sub(r"\D", "", s)


def categorias_de(f: Ficha) -> set[str]:
    """As causas que se pode **ler** desta citação. Multirrótulo.

    Nenhum detector aqui consulta o resultado de um sistema para decidir a
    categoria de uma citação — se consultasse, a tabela diria "o transformer
    vai bem onde o transformer vai bem". A única exceção declarada é
    `lei_x_caso`, que é por definição uma discordância entre o ouro e o que
    **algum** detector marcou na mesma região, e por isso é simétrica: não
    favorece nenhum dos dois braços.
    """
    fora: set[str] = set()
    t = f.trecho
    ctx = f.texto[max(0, f.inicio - 60):min(len(f.texto), f.fim + 60)]

    if sum(1 for a, b in f.crus if a < f.fim and f.inicio < b) >= 2:
        fora.add("subtoken_quebrado")

    if f.classe_de_ouro == "incompleta" or not RX_DIGITO.search(t):
        fora.add("incompleta_generica")

    if RX_OCR.search(t) or RX_OCR.search(ctx):
        fora.add("ocr")

    if tem_classe_processual(t):
        fora.add("alias_classe_processual")

    if RX_CNJ.search(t):
        fora.add("cnj")

    if RX_TRIBUNAL.search(t):
        fora.add("abreviacao_tribunal")

    # SOURCE × EXTERNAL: o número desta citação é o do próprio processo? A
    # prova é ele aparecer no cabeçalho, que é onde o documento se identifica.
    corrida = _maior_corrida_de_digitos(t)
    if corrida:
        cabecalho = f.texto[:_corte_do_cabecalho(f.texto)]
        d = _so_digitos(corrida)
        if len(d) >= 6 and (corrida in cabecalho
                            or d in _so_digitos(cabecalho)):
            fora.add("source_x_external")

    if f.tipo_de_ouro and any(tp != f.tipo_de_ouro for tp in f.tipos_previstos):
        fora.add("lei_x_caso")

    if RX_METADADO.search(t):
        fora.add("metadado")

    if any(abs(a - f.fim) <= JANELA_ENUMERACAO
           or abs(f.inicio - b) <= JANELA_ENUMERACAO
           for a, b in f.vizinhos):
        fora.add("enumeracao")

    if f.inicio < _corte_do_cabecalho(f.texto):
        fora.add("cabecalho")

    if RX_ESPACO.search(t):
        fora.add("espaco")

    # Menção duplicada: o mesmo identificador aparece de novo no documento.
    # Sem isto, um `REsp 1.111/SP` citado três vezes vira três erros
    # independentes na tabela, e a impressão é de três problemas.
    if corrida and f.texto.count(corrida) > 1:
        fora.add("mencao_duplicada")
    elif not corrida:
        chave = re.sub(r"\W+", " ", t.lower()).strip()
        if len(chave) >= 8 and f.texto.lower().count(chave) > 1:
            fora.add("mencao_duplicada")

    return fora


# ---------------------------------------------------------------------------
# A tabela
# ---------------------------------------------------------------------------


def tabular(corpus: str, itens: list[dict], *, exemplos: int = 3) -> list[dict]:
    """Uma linha por categoria: quantas, que fração do ouro, e o recall de cada
    sistema **dentro** dela.

    O que a tabela reporta por sistema é **recall**, e não contagem de erro,
    pelo mesmo motivo de `ensemble.categorizar_erros`: contagem ordena as
    categorias por frequência e a leitura vira "erra mais onde há mais". `n`
    fica na linha para que um 1,000 sobre 2 citações não seja lido como padrão.
    """
    total = len(itens)
    linhas: list[dict] = []
    ordem = [*CATEGORIAS, "sem_categoria", "TOTAL"]
    for cat in ordem:
        if cat == "TOTAL":
            sel = itens
        elif cat == "sem_categoria":
            sel = [i for i in itens if not i["categorias"]]
        else:
            sel = [i for i in itens if cat in i["categorias"]]
        linha: dict = {
            "corpus": corpus,
            "categoria": cat,
            "n_citacoes": len(sel),
            "fracao_do_ouro": round(len(sel) / total, 4) if total else None,
        }
        for s in SISTEMAS:
            vp = sum(1 for i in sel if i["achou"][s])
            linha[f"vp_{s.lower()}"] = vp
            linha[f"recall_{s.lower()}"] = round(vp / len(sel), 4) if sel else None
        exs = [i["trecho"] for i in sel[:exemplos]]
        for k in range(exemplos):
            linha[f"exemplo_{k + 1}"] = (
                exs[k][:90].replace("\n", "\\n") if k < len(exs) else "")
        linhas.append(linha)
    return linhas


def gravar_csv(linhas: list[dict], destino: Path) -> Path:
    if not linhas:
        raise ValueError(f"nada a gravar em {destino}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    return destino


def _imprimir(linhas: list[dict]) -> None:
    cab = f"{'categoria':<26}{'n':>5}{'frac':>8}"
    for s in SISTEMAS:
        cab += f"{s[:6]:>9}"
    print(cab)
    for l in linhas:
        s = f"{l['categoria']:<26}{l['n_citacoes']:>5}"
        s += f"{l['fracao_do_ouro']:>8.3f}" if l["fracao_do_ouro"] is not None else f"{'-':>8}"
        for k in SISTEMAS:
            v = l[f"recall_{k.lower()}"]
            s += f"{v:>9.4f}" if v is not None else f"{'-':>9}"
        print(s)


# ---------------------------------------------------------------------------
# Corpus 1: BRACIS, metade AJUSTE, ouro humano
# ---------------------------------------------------------------------------


def itens_bracis(checkpoint: str | None = None, parte: str = "ajuste",
                 decodificador: str = "desduplica") -> list[dict]:
    """Uma entrada por citação de ouro da metade AJUSTE, já categorizada."""
    import uniao as U

    if parte != "ajuste":
        raise ValueError(
            "REGRA 0: a metade LACRADA não é lida aqui. `abrir_lacrado.py` é "
            "quem a abre, uma vez, depois do congelamento.")

    dados = U.montar(checkpoint or U.CHECKPOINT, parte, decodificador)
    achados = {s: U.medir_politica(dados, s)["_achados"] for s in SISTEMAS}

    itens: list[dict] = []
    for d in dados:
        crus = [(s.inicio, s.fim) for s in d["crus"]]
        for c in d["ouro"]:
            # `tipos_previstos`: o que qualquer detector chamou esta região.
            # É o insumo de `lei_x_caso`, e vem dos dois braços somados
            # justamente para não medir a discordância de um só.
            tipos = {
                s.tipo for s in (*d["regras"], *d["transformer"])
                if U.iou((c.inicio, c.fim), (s.inicio, s.fim)) >= 0.5
            }
            f = Ficha(
                doc=d["doc"], texto=d["texto"], inicio=c.inicio, fim=c.fim,
                trecho=c.trecho, tipo_de_ouro=c.tipo,
                classe_de_ouro=c.classificacao,
                vizinhos=[(o.inicio, o.fim) for o in d["ouro"] if o is not c],
                crus=crus, tipos_previstos=tipos,
            )
            chave = (c.documento_id, c.citacao_id)
            itens.append({
                "id": f"{c.documento_id}/{c.citacao_id}",
                "trecho": c.trecho,
                "categorias": categorias_de(f),
                "achou": {s: chave in achados[s] for s in SISTEMAS},
            })
    return itens


# ---------------------------------------------------------------------------
# Corpus 2: dev de máquina — o ouro que inverte o ranking (D-25)
# ---------------------------------------------------------------------------


def itens_maquina(nome_do_cache: str) -> list[dict]:
    """O mesmo, sobre um cache de inferência do dev de **máquina**.

    O ouro aqui é a saída da trilha verde, não anotação humana: 62,8% dele foi
    escrito pelo próprio motor de regras (D-25). Medir "quem é melhor" contra
    ele mede concordância com quem o escreveu — a tabela existe para mostrar
    **em que categorias** essa concordância se concentra, e não para eleger
    ninguém.
    """
    from tagger.avaliacao import ensemble as E
    from tagger.avaliacao.cache_inferencia import ler_cache
    from tagger.avaliacao.limiares import spans_argmax
    from tagger.dados.persistencia import BASE

    pasta = Path(nome_do_cache)
    if not pasta.exists():
        pasta = BASE.parent / "cache" / nome_do_cache
    cache = ler_cache(pasta)
    if E.e_particao_humana(cache.manifesto):
        raise ValueError(
            f"{pasta.name} é de partição humana ({E.parte_do_cache(cache.manifesto)}) "
            f"— sem anotação terminada não há métrica ali, só cache.")

    lacrados = E.pacotes_lacrados()
    espaco = cache.espaco
    mascarar = espaco.mascarar

    brutos = {d.packet_id: [s for s, _ in spans_argmax(d.texto, ts, espaco)]
              for d, ts in cache.pares()}
    docs = [d for d in cache.documentos
            if E.base_do_packet(d.packet_id) not in lacrados]
    if not docs:
        raise ValueError(f"{pasta.name}: todos os documentos estão lacrados.")

    def _tipo(rotulo: str) -> str:
        return "lei" if rotulo in ("LAW", "LAW_REFERENCE") else "jurisprudencia"

    itens: list[dict] = []
    for d in docs:
        regras = E.spans_das_regras(d, espaco)
        transf = brutos.get(d.packet_id, [])
        combinado = E.combinar(regras, transf, mascarar)
        saidas = {"RULES": combinado["regras"],
                  "TRANSFORMER": combinado["transformer"],
                  "UNION": combinado["uniao"]}
        ouro = [s for s in d.spans if s.rotulo in mascarar]
        crus = [(s.inicio, s.fim) for s in transf]
        for c in ouro:
            tipos = {
                _tipo(s.rotulo) for s in (*regras, *transf)
                if _iou((c.inicio, c.fim), (s.inicio, s.fim)) >= 0.5
            }
            f = Ficha(
                doc=d.packet_id, texto=d.texto, inicio=c.inicio, fim=c.fim,
                trecho=c.texto, tipo_de_ouro=_tipo(c.rotulo),
                vizinhos=[(o.inicio, o.fim) for o in ouro if o is not c],
                crus=crus, tipos_previstos=tipos,
            )
            itens.append({
                "id": f"{d.packet_id}:{c.inicio}-{c.fim}",
                "trecho": c.texto,
                "categorias": categorias_de(f),
                # Sem exigir rótulo: ver o cabeçalho do módulo. O critério
                # frouxo só pode ajudar as regras, que é o lado que sai mal
                # neste corpus — então ele não fabrica o resultado de D-25.
                "achou": {
                    s: any(_iou((c.inicio, c.fim), (p.inicio, p.fim)) >= 0.5
                           for p in saidas[s])
                    for s in SISTEMAS
                },
            })
    return itens


def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    i = min(a[1], b[1]) - max(a[0], b[0])
    if i <= 0:
        return 0.0
    return i / ((a[1] - a[0]) + (b[1] - b[0]) - i)


# ---------------------------------------------------------------------------
# O relatório antigo, por citação — preservado
# ---------------------------------------------------------------------------


def relatorio_por_citacao() -> int:
    """A lista de quem derrubou o número, uma linha por citação.

    Roda sobre os **26** acórdãos, e por isso não é medida de nada: é a
    ferramenta de depuração do extrator, anterior à partição (D-20). Fica
    porque continua sendo o jeito mais rápido de olhar um erro concreto.
    """
    import kaggle_metric as KM
    from classificar import classificar, indice_padrao
    from extrair import extrair
    from gabarito import carregar, documentos, texto_do_documento

    indice = indice_padrao()
    ouro = collections.defaultdict(list)
    for c in carregar(DESAFIO):
        ouro[c.documento_id].append(c)

    contas: collections.Counter = collections.Counter()
    linhas: list[str] = []
    espurias: list[str] = []

    for doc in documentos(DESAFIO):
        texto = texto_do_documento(doc, DESAFIO)
        decisoes = [classificar(s, indice, texto) for s in extrair(texto)]
        golds = [
            {"inicio": c.inicio, "fim": c.fim, "classe": c.classificacao,
             "doc_ids": {str(c.id_canonico)} if c.id_canonico else set(),
             "trecho": c.trecho, "nivel": c.nivel}
            for c in sorted(ouro[doc], key=lambda x: x.inicio)
        ]
        preds = [
            {"inicio": d.inicio, "fim": d.fim, "classe": d.classificacao,
             "id_canonico": str(d.id_canonico) if d.id_canonico is not None else "",
             "trecho": d.trecho, "rota": d.rota}
            for d in decisoes
        ]
        pares, sem_par_g, sem_par_p = KM._casar(golds, preds)

        for gi, pi in pares:
            g, p = golds[gi], preds[pi]
            if g["classe"] != p["classe"]:
                contas[f"CLASSE {g['classe']}->{p['classe']}"] += 1
                linhas.append(
                    f"CLASSE  n{g['nivel']} {g['classe']:>10} -> {p['classe']:<10} "
                    f"[{p['rota']}] {g['trecho'][:52]!r}")
            elif g["classe"] == "real" and p["id_canonico"] not in g["doc_ids"]:
                contas["LINK errado"] += 1
                linhas.append(
                    f"LINK    n{g['nivel']} esperado {sorted(g['doc_ids'])} "
                    f"veio {p['id_canonico']!r} {g['trecho'][:52]!r}")
            else:
                contas["OK"] += 1

        for gi in sem_par_g:
            g = golds[gi]
            contas[f"PERDIDA {g['classe']}"] += 1
            linhas.append(
                f"PERDIDA n{g['nivel']} {g['classe']:>10}    {g['trecho'][:60]!r}")

        casados = [golds[gi] for gi, _ in pares]
        for pi in sem_par_p:
            p = preds[pi]
            if any(KM._contida(p, g) for g in casados):
                contas["extra tolerada"] += 1
                continue
            contas[f"ESPURIA {p['classe']}"] += 1
            espurias.append(
                f"ESPURIA {p['classe']:>10} [{p['rota']}] {p['trecho'][:56]!r}")

    print("=== contagem ===")
    for k, v in contas.most_common():
        print(f"  {v:>4}  {k}")
    print(f"\n=== {len(linhas)} erros sobre gold ===")
    for l in linhas:
        print(" ", l)
    print(f"\n=== {len(espurias)} espúrias ===")
    for l in espurias[:30]:
        print(" ", l)
    return 0


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clusters", action="store_true",
                    help="a tabela de causas (padrão: o relatório por citação)")
    ap.add_argument("--parte", default="ajuste", choices=["ajuste"],
                    help="só AJUSTE; a metade lacrada não é lida aqui")
    ap.add_argument("--ouro-maquina", default=None, metavar="CACHE",
                    help="roda no dev de máquina em vez do BRACIS")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--decodificador", default="desduplica",
                    choices=["desduplica", "concatena"])
    a = ap.parse_args()

    if not a.clusters:
        return relatorio_por_citacao()

    if a.ouro_maquina:
        corpus = f"maquina:{Path(a.ouro_maquina).name}"
        itens = itens_maquina(a.ouro_maquina)
        destino = LOGS / f"clusters_erros__{Path(a.ouro_maquina).name}.csv"
        aviso = ("ouro de MÁQUINA: 62,8% dele foi escrito pelo motor de regras "
                 "(D-25). Nenhuma linha aqui elege sistema.")
    else:
        corpus = f"bracis:{a.parte}"
        itens = itens_bracis(a.checkpoint, a.parte, a.decodificador)
        destino = LOGS / f"clusters_erros_bracis_{a.parte}.csv"
        aviso = "ouro HUMANO (JusBrasil / BRACIS), metade AJUSTE."

    linhas = tabular(corpus, itens)
    print(f"{aviso}\n{len(itens)} citações de ouro\n")
    _imprimir(linhas)
    gravar_csv(linhas, destino)

    resumo = destino.with_suffix(".json")
    resumo.write_text(json.dumps({
        "corpus": corpus,
        "n_citacoes": len(itens),
        "criterio": ("IoU >= 0,5 com o tipo batendo" if not a.ouro_maquina
                     else "IoU >= 0,5, sem exigir rótulo"),
        "multirrotulo": True,
        "linhas": linhas,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {destino}\n-> {resumo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
