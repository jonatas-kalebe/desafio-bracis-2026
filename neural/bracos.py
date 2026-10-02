"""Os três braços de predição, com a MESMA decisão final (índice da base + normativos).

* `regras`  — solucao.pipeline.prever_texto (extração por regex).
* `neural`  — SEM regex: detector (cabeça B) -> Laya -> índice. `real` só com registro
              na base, então τ continua protegido também aqui.
* `hibrido` — regras + detector: a cabeça A refina a borda dos spans das regras, a
              cabeça B acrescenta o que as regras não viram (se a Laya confirmar), e a
              Laya poda span de regra que ela e o detector rejeitam juntos.

`sabotagem` (só avaliação): apaga/corta spans das regras para medir a
sobrevivência do híbrido quando um braço falha.
"""
from __future__ import annotations

import os
import random
import re
import sys
import unicodedata
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent / "solucao"))

import pipeline as P  # noqa: E402
from classificar import classificar  # noqa: E402
from extrair import Span, extrair  # noqa: E402

from layout import normalizar  # noqa: E402,F401  (a MESMA forma canônica das regras)

LIMIAR_NAO_REF = 0.5
LIMIAR_NAO_REF_REGRA = 0.95
#: Ano (19xx/20xx) com qualquer posição lida como letra de OCR (`ZOZZ`, `2O1S`, `l998`).
_RX_ANO_OCR = re.compile(r"(?<![A-Za-z0-9])[12lIZ][09O][\dOoIlZzSsBbgq]{2}(?![A-Za-z0-9])")


def _tem_ano(trecho: str) -> bool:
    """Algum dígito (o ano espaçado `2 0 2 5` gruda nas letras ao normalizar) ou
    um ano inteiro em letras de OCR (`ZOZZ`)."""
    return any(ch.isdigit() for ch in trecho) or bool(
        _RX_ANO_OCR.search(trecho) or _RX_ANO_OCR.search(normalizar(trecho)))


#: Pesos vigentes (promovidos em 23/09/2026 pela rodada r12 de `neural.avaliar`).
#: `BRACIS_ARTEFATOS` ou `<raiz>/artifacts` (no repositório standalone, `<repo>/artifacts`).
_ARTEFATOS = (Path(os.environ["BRACIS_ARTEFATOS"]) if os.environ.get("BRACIS_ARTEFATOS")
              else AQUI.parents[1] / "artifacts")
DETECTOR_VIGENTE = _ARTEFATOS / "bracis_detector_v3"
LAYA_VIGENTE = _ARTEFATOS / "bracis_laya_v3"


_RX_SUFIXO_TRIBUNAL = re.compile(
    r"\s*,?\s*(?:d[aeo]s?|no|na)\s+(?:STF|STJ|TST|TSE|STM|Supremo|Superior|Tribunal|Colendo|Egrégio)\b",
    re.IGNORECASE)


_RX_PREFIXO_TRIBUNAL = re.compile(
    r"(?:(?:o|a|pelo|pela)\s+)?(?:STF|STJ|TST|TSE|STM|Supremo\s+Tribunal\s+Federal|Superior\s+Tribunal\s+de\s+"
    r"Justi[çc]a|Tribunal\s+Superior\s+do\s+Trabalho|Tribunal\s+Superior\s+Eleitoral|Superior\s+Tribunal\s+Militar)"
    r"\s*,?\s*(?:no|na|nos|nas|em)\s+(?=\S)",
    re.IGNORECASE)


_RX_CONECTIVO_FINAL = re.compile(r"[\s,]+(?:d[oa]s?|n[oa]s?|em|de|pelo|pela)\s*$", re.IGNORECASE)


def aparar_ident(texto: str, a: int, b: int) -> tuple[int, int]:
    """Convenção de borda do gabarito para julgado com número: classe + número
    (+ UF). O tribunal DEPOIS do número (`…84.083/RS do Supremo Tribunal
    Federal`) não faz parte do span — o detector às vezes o inclui. Nem o
    tribunal ANTES da classe (`Superior Tribunal Militar no Agravo Interno nº …`:
    o detector v3 passou a incluí-lo, IoU 0,47 no cego_v2)."""
    m = _RX_PREFIXO_TRIBUNAL.match(texto, a, b)
    if m and any(ch.isdigit() for ch in texto[m.end():b]):
        a = m.end()
    trecho = texto[a:b]
    ult = max((i for i, c in enumerate(trecho) if c.isdigit()), default=-1)
    if ult < 0:
        return a, b
    m = _RX_SUFIXO_TRIBUNAL.search(trecho, ult + 1)
    if m:
        b = a + m.start()
        while b > a and texto[b - 1] in " \n\t,;:":
            b -= 1
    return a, b


def _digitos(s: str) -> int:
    return sum(c.isdigit() for c in s)


def _limiar(c: dict) -> float:
    """Quanto de NAO_REF a Laya precisa para vetar o candidato.

    Os três membros (regra, cabeça A, cabeça B) na MESMA borda: a Laya sozinha
    não veta — medido no bench só-conjunto, ela derrubava `aGr na rcL 64,115| ba`
    (inventada) com NAO_REF 0,97 contra a unanimidade. Com a regra: quase certeza.
    Só neural: maioria simples."""
    if {"regra", "A", "B"} <= set(c.get("apoio", ())):
        return 1.01
    return LIMIAR_NAO_REF_REGRA if c.get("origem", "").startswith("regra") else LIMIAR_NAO_REF


def _decisao(texto, inicio, fim, familia, indice, forcar_incompleta=False) -> dict:
    trecho_norm = normalizar(texto[inicio:fim])
    fam = {"IDENT": "identificada", "NORMA": "normativa", "GENER": "generica"}.get(familia, familia)
    fam = P.familia_de(fam, trecho_norm)
    dec = classificar(Span(inicio, fim, trecho_norm, fam), indice, texto)
    # A Laya só decide completude quando o resolvedor normativo NÃO leu a
    # citação (`nenhuma`): se ele identificou artigo + lei, completude é fato —
    # `art. 121 da CLT` com OCR pesado virava `incompleta` pela opinião da Laya.
    forcar_incompleta = forcar_incompleta and ":nenhuma:" in (dec.rota or "")
    if dec.classificacao == "real" and dec.id_canonico is not None:
        classe, idc = "real", dec.id_canonico
    elif fam == "generica" or dec.classificacao == "incompleta" or forcar_incompleta:
        classe, idc = "incompleta", None
    else:
        classe, idc = "inventada", None
    return {"inicio": inicio, "fim": fim, "trecho": texto[inicio:fim], "tipo": dec.tipo,
            "classificacao": classe, "id_canonico": idc, "confianca": P.confianca_final(dec),
            "rota": dec.rota}


def conferir_pesos() -> None:
    """Os pesos vigentes são os do manifesto `neural/PESOS.json` (sha256)? Pesos
    ficam fora do git: sem esta conferência, a submissão poderia sair de um
    arquivo trocado sem ninguém ver."""
    import hashlib
    import json as _json
    man = _json.loads((AQUI / "PESOS.json").read_text(encoding="utf-8-sig"))
    for p in man["pesos"]:
        h = hashlib.sha256()
        arq = _ARTEFATOS / Path(p["caminho"]).relative_to("artifacts")
        if not arq.is_file():
            raise FileNotFoundError(f"peso ausente: {arq} (rode `python baixar_pesos.py`)")
        with arq.open("rb") as fh:
            for bloco in iter(lambda: fh.read(1 << 24), b""):
                h.update(bloco)
        if h.hexdigest() != p["sha256"]:
            raise RuntimeError(f"peso vigente diferente do manifesto: {p['caminho']}")


class Neural:
    def __init__(self, indice, pasta_det=None, pasta_ver=None, com_laya: bool = True):
        from neural import detector as D
        from neural import verificador as V
        self.D = D
        if pasta_det is None and pasta_ver is None:
            conferir_pesos()
        self.m, self.tok, self.cfg = D.carregar(pasta=pasta_det or DETECTOR_VIGENTE)
        self.m.to(D.DEV).eval()
        self.ver = V.Verificador(pasta=pasta_ver or LAYA_VIGENTE) if com_laya else None
        self.indice = indice

    def candidatos(self, texto, marcas=None, cabeca="B"):
        cs = self.D.prever(self.m, self.tok, texto, marcas, cabeca=cabeca,
                           max_len=self.cfg.get("max_len", 256))
        for c in cs:
            if c["familia"] == "IDENT":
                c["inicio"], c["fim"] = aparar_ident(texto, c["inicio"], c["fim"])
            # conectivo solto na borda (`…0000 do`): a citação acaba antes dele
            m = _RX_CONECTIVO_FINAL.search(texto, c["inicio"], c["fim"])
            if m and m.start() > c["inicio"]:
                c["fim"] = m.start()
            # a citação nunca termina NO MEIO de um número (`…00.000|0`): estende
            while 0 < c["fim"] < len(texto) and texto[c["fim"] - 1].isdigit() and texto[c["fim"]].isdigit():
                c["fim"] += 1
        return [c for c in cs if c["fim"] > c["inicio"]]

    def decidir(self, texto, cands) -> list[dict]:
        probs = self.ver.probs(texto, [(c["inicio"], c["fim"]) for c in cands])
        saida = []
        for c, p in zip(cands, probs):
            # Span de REGRA só cai com NAO_REF quase certo: em texto normal a regra é
            # precisa, e uma Laya errada não pode derrubar o que a regra acertou.
            if p.get("NAO_REF", 0) >= _limiar(c):
                # Rejeitado: o grupo ainda pode ter a borda certa (regra truncada
                # pela sabotagem/OCR, cabeças acertando). Tenta as alternativas.
                alts = c.get("alternativas") or []
                if not alts:
                    continue
                ps = self.ver.probs(texto, [(x["inicio"], x["fim"]) for x in alts])
                for x, px in zip(alts, ps):
                    if px.get("NAO_REF", 0) < _limiar(x):
                        c, p = x, px
                        break
                else:
                    continue
            # Política v2: julgado SEM número só é citação com âncora (tribunal +
            # ANO + relator). `Superior Tribunal Militar` solto (cego_v4) não
            # aponta julgado nenhum. O sinal é o dígito do ano — a âncora de
            # relatoria por regex foi medida e REPROVADA: o OCR extremo a
            # destrói (`rel aTO r Ia`) e o filtro derrubava genéricas legítimas
            # (bench_extremo 1,09996 -> 1,0405). O ano pode vir todo em letra de
            # OCR (`ZOZZ` = 2022): conta como ano.
            if c["familia"] == "GENER" and not _tem_ano(texto[c["inicio"]:c["fim"]]):
                continue
            d = _decisao(texto, c["inicio"], c["fim"], c["familia"], self.indice,
                         forcar_incompleta=p.get("INCOMPLETA", 0) > p.get("COMPLETA", 0)
                         and c["familia"] != "IDENT")
            d["laya"] = p
            d["origem"] = c.get("origem", "neural")
            saida.append(d)
        return P.deduplicar(saida)

    def prever(self, texto: str, sabotagem: random.Random | None = None) -> list[dict]:
        b = self.candidatos(texto)
        if sabotagem is not None:
            b, _ = sabotar_neural(b, [], sabotagem)
        return self.decidir(texto, [{**c, "origem": "neural"} for c in b])

    def prever_cabeca_a(self, texto: str) -> list[dict]:
        """A cabeça A ISOLADA: recebe as marcas das regras, mas só os spans DELA
        seguem (sem os spans das regras, sem a cabeça B). Mede a refinadora sozinha
        — o portão de regressão exige que ela também não piore."""
        marcas = [(s.inicio, s.fim) for s in extrair(texto)]
        a = self.candidatos(texto, marcas, cabeca="A")
        return self.decidir(texto, [{**c, "origem": "neural"} for c in a])


def _iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    uni = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / uni if uni else 0.0


def _sorteio_do_span(base: int, inicio: int) -> random.Random:
    """Sorteio da sabotagem de UM span: depende só do documento e da posição do
    span. Com um fluxo sequencial, um span a mais ou a menos em qualquer lugar do
    documento mudava a sabotagem de TODOS os seguintes (o portão media sorteio)."""
    return random.Random(f"{base}:{inicio}")


def sabotar_regras(spans, texto, rng: random.Random, p_apagar=0.3, p_cortar=0.3):
    out = []
    base = rng.getrandbits(32)
    for s in spans:
        rng = _sorteio_do_span(base, s.inicio)
        r = rng.random()
        if r < p_apagar:
            continue
        if r < p_apagar + p_cortar and s.fim - s.inicio > 6:
            corte = rng.randint(2, (s.fim - s.inicio) // 2)
            a, b = (s.inicio + corte, s.fim) if rng.random() < 0.5 else (s.inicio, s.fim - corte)
            s = Span(a, b, texto[a:b], s.familia)
        out.append(s)
    return out


def sabotar_neural(b: list[dict], a: list[dict], rng: random.Random,
                   p_apagar=0.3, p_cortar=0.3) -> tuple[list[dict], list[dict]]:
    """Falha do MEMBRO neural: apaga/corta spans da cabeça B e, junto, os da cabeça A
    que caem no mesmo lugar — as duas cabeças dividem o encoder, então quando ele
    lê mal um trecho as duas erram ali."""
    a = list(a)
    saida_b = []
    base = rng.getrandbits(32)
    for c in b:
        rng = _sorteio_do_span(base, c["inicio"])
        r = rng.random()
        vizinhos = [x for x in a if _sobrepoe(x, c)]
        if r < p_apagar:
            a = [x for x in a if not any(x is v for v in vizinhos)]
            continue
        if r < p_apagar + p_cortar and c["fim"] - c["inicio"] > 6:
            corte = rng.randint(2, (c["fim"] - c["inicio"]) // 2)
            do_inicio = rng.random() < 0.5

            def cortar(x):
                if x["fim"] - x["inicio"] <= corte + 2:
                    return x
                return {**x, "inicio": x["inicio"] + corte} if do_inicio else {**x, "fim": x["fim"] - corte}
            c = cortar(c)
            a = [cortar(x) if any(x is v for v in vizinhos) else x for x in a]
        saida_b.append(c)
    return saida_b, a


def prever_regras_sabotadas(texto, indice, rng: random.Random) -> list[dict]:
    """O braço de regras SOZINHO sob a mesma falha que a sabotagem do híbrido."""
    spans = sabotar_regras(extrair(texto), texto, rng)
    return P.deduplicar([d for s in spans if (d := P.decidir(texto, s, indice))])


class Hibrido:
    def __init__(self, neural: Neural):
        self.n = neural

    def prever(self, texto: str, sabotagem: random.Random | None = None,
               sabotagem_neural: random.Random | None = None) -> list[dict]:
        return self.n.decidir(texto, self.grupos(texto, sabotagem, sabotagem_neural))

    def grupos(self, texto: str, sabotagem: random.Random | None = None,
               sabotagem_neural: random.Random | None = None) -> list[dict]:
        """Candidatos arbitrados (com `alternativas`), ANTES da Laya — é também o
        que o treino em conjunto da Laya consome."""
        regras = extrair(texto)
        if sabotagem is not None:
            regras = sabotar_regras(regras, texto, sabotagem)
        marcas = [(s.inicio, s.fim) for s in regras]
        a = self.n.candidatos(texto, marcas, cabeca="A")      # refina bordas das regras
        b = self.n.candidatos(texto, None, cabeca="B")        # descobre sozinho
        if sabotagem_neural is not None:
            b, a = sabotar_neural(b, a, sabotagem_neural)
        fam_regra = {"identificada": "IDENT", "normativa": "NORMA", "generica": "GENER"}
        todos = ([{"inicio": s.inicio, "fim": s.fim, "familia": fam_regra[s.familia], "origem": "regra"}
                  for s in regras]
                 + [{**x, "origem": "A"} for x in a] + [{**x, "origem": "B"} for x in b])
        return arbitrar(texto, sem_genericas_sobre_numeradas(texto, todos))


def sem_genericas_sobre_numeradas(texto: str, todos: list[dict]) -> list[dict]:
    """A mesma política de `extrair.sem_generica_sobre_numerada`, para qualquer
    membro: um span GENER que contém uma citação numerada da REGRA sai antes da
    arbitragem (senão a contenção daria a vitória à genérica, e a `real`
    viraria `incompleta`)."""
    from extrair import _contem_estrito, numerada_que_vence_generica
    numeradas = [c for c in todos if c["origem"] == "regra" and c["familia"] == "IDENT"
                 and numerada_que_vence_generica(texto[c["inicio"]:c["fim"]])]
    if not numeradas:
        return todos
    # Só a genérica ESTRITAMENTE maior sai: um GENER com a mesma borda da numerada
    # é apoio ao mesmo span (sem ele a Laya passaria a poder vetar uma `real`).
    return [c for c in todos
            if not (c["familia"] == "GENER"
                    and any(_contem_estrito(c["inicio"], c["fim"], n["inicio"], n["fim"]) for n in numeradas))]


def _sobrepoe(x, y) -> bool:
    """QUALQUER interseção agrupa: duas citações distintas nunca se sobrepõem, e
    exigir metade deixava `verbete Súm. 1` (encoder cortado) fora do grupo da
    regra `Súm. 187/STJ` — virava uma súmula 1 espúria."""
    return min(x["fim"], y["fim"]) > max(x["inicio"], y["inicio"])


def arbitrar(texto: str, todos: list[dict]) -> list[dict]:
    """Um candidato por grupo de spans sobrepostos (regra, cabeça A, cabeça B).

    Ordem de preferência:
    1. o span que CONTÉM os outros e acrescenta conteúdo — conserta o corte de
       QUALQUER membro (regra truncada, ou encoder que leu metade e fez as duas
       cabeças errarem juntas);
    2. sem contenção (sobreposição parcial), o span em que as DUAS cabeças
       concordam — a A corrige a borda da regra, a B nem olha a regra;
    3. a regra; sem regra, a cabeça B.
    (Consenso antes de contenção foi medido e reprovado: com o membro neural
    sabotado, A e B cortadas no mesmo lugar venciam a regra inteira — o híbrido
    ficava PIOR que as regras sozinhas.)
    Os demais spans do grupo vão em `alternativas`, na mesma ordem: se a Laya
    rejeitar o escolhido, `Neural.decidir` tenta o próximo em vez de perder o
    grupo inteiro. A origem registra quem apoiou (a Laya poda com limiar por origem)."""
    grupos: list[list[dict]] = []
    for c in sorted(todos, key=lambda x: (x["inicio"], -(x["fim"] - x["inicio"]))):
        for g in grupos:
            if any(_sobrepoe(c, y) for y in g):
                g.append(c)
                break
        else:
            grupos.append([c])
    saida = []
    for g in grupos:
        origens = {c["origem"] for c in g}

        def contem_todos(c):
            return all(c["inicio"] <= y["inicio"] and c["fim"] >= y["fim"] for y in g)

        maiores = [c for c in g if contem_todos(c)
                   and any((y["inicio"], y["fim"]) != (c["inicio"], c["fim"])
                           and (texto[c["inicio"]:y["inicio"]] + texto[y["fim"]:c["fim"]]).strip()
                           for y in g)]
        regra = next((c for c in g if c["origem"] == "regra"), None)
        bs = [c for c in g if c["origem"] == "B"]
        consenso = [c for c in bs if any((y["inicio"], y["fim"]) == (c["inicio"], c["fim"])
                                         for y in g if y["origem"] == "A")]
        uniao = []
        if not maiores and len({(c["inicio"], c["fim"]) for c in g}) > 1:
            # Sobreposição PARCIAL: cada membro viu um pedaço da mesma citação
            # (regra começando antes, encoder cortando o fim). A união cobre os dois.
            a0, b0 = min(c["inicio"] for c in g), max(c["fim"] for c in g)
            base = regra or (bs or g)[0]
            uniao = [{**base, "inicio": a0, "fim": b0, "origem": "uniao"}]
        ordem = (sorted(maiores, key=lambda c: c["fim"] - c["inicio"]) + uniao + consenso
                 + ([regra] if regra is not None else []) + bs + g)
        vistos, fila = set(), []
        for c in ordem:
            if (c["inicio"], c["fim"]) not in vistos:
                vistos.add((c["inicio"], c["fim"]))
                fila.append(c)

        def rotular(c):
            # regra pura só quando a regra venceu sozinha (bordas que nenhuma cabeça confirmou)
            apoio = {y["origem"] for y in g if (y["inicio"], y["fim"]) == (c["inicio"], c["fim"])}
            c = {**c, "apoio": sorted(apoio & {"regra", "A", "B"})}
            # Mesmo span da regra: a FAMÍLIA é a da regra (ela sabe qual padrão
            # casou). O consenso A==B dava a família: `AR 2785` (ação rescisória)
            # lido LEI pelas cabeças virava "lei sem norma" em vez do `real`.
            if regra is not None and (regra["inicio"], regra["fim"]) == (c["inicio"], c["fim"]):
                c["familia"] = regra["familia"]
            if "regra" in origens and apoio == {"regra"}:
                return {**c, "origem": "regra"}
            return {**c, "origem": "regra+neural" if "regra" in origens else "neural"}

        escolhido = rotular(fila[0])
        escolhido["alternativas"] = [rotular(c) for c in fila[1:]]
        saida.append(escolhido)
    return saida


def prever_regras(texto, indice) -> list[dict]:
    return P.prever_texto(texto, indice)
