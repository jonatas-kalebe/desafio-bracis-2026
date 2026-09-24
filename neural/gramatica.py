"""Gramática gerativa de citações — a fonte de VARIEDADE do treino neural.

Não sai do gabarito oficial nem dos conjuntos cegos: é a forma como tribunais e
advogados brasileiros escrevem citações (classes, siglas, números, UF, leis,
súmulas, âncoras sem número), combinada ao acaso. Cada citação gerada carrega:

* `familia` (rótulo do detector): IDENT (julgado com número), NORMA (artigo de
  lei ou súmula), GENER (julgado sem número, com âncora tribunal+ano+relator);
* `laya` (rótulo do verificador): COMPLETA, INCOMPLETA ou NAO_REF.

Também gera QUASE-citações (NAO_REF, família O): menções sem âncora, números
administrativos com sigla, "o referido acórdão". São elas que ensinam o
detector e a Laya a NÃO disparar — a política v2 do desafio.
"""
from __future__ import annotations

import random

UFS = ("AC AL AP AM BA CE DF ES GO MA MT MS MG PA PB PR PE PI RJ RN RS RO RR SC SP SE TO").split()
TRIBUNAIS = {
    "STF": "Supremo Tribunal Federal", "STJ": "Superior Tribunal de Justiça",
    "TST": "Tribunal Superior do Trabalho", "TSE": "Tribunal Superior Eleitoral",
    "STM": "Superior Tribunal Militar",
}
#: (extenso, siglas possíveis) por tribunal
CLASSES = {
    "STF": [("Recurso Extraordinário", ["RE"]), ("Agravo em Recurso Extraordinário", ["ARE"]),
            ("Reclamação", ["Rcl", "RCL"]), ("Habeas Corpus", ["HC"]),
            ("Mandado de Segurança", ["MS"]), ("Ação Direta de Inconstitucionalidade", ["ADI"]),
            ("Arguição de Descumprimento de Preceito Fundamental", ["ADPF"]),
            ("Recurso Ordinário em Habeas Corpus", ["RHC"]), ("Inquérito", ["Inq"]),
            ("Ação Penal", ["AP"]), ("Suspensão de Segurança", ["SS"]), ("Petição", ["Pet"])],
    "STJ": [("Recurso Especial", ["REsp", "Resp", "RESP", "R.Esp."]),
            ("Agravo em Recurso Especial", ["AREsp", "AResp"]), ("Habeas Corpus", ["HC"]),
            ("Recurso em Habeas Corpus", ["RHC"]), ("Recurso em Mandado de Segurança", ["RMS"]),
            ("Mandado de Segurança", ["MS"]), ("Conflito de Competência", ["CC"]),
            ("Embargos de Divergência em Recurso Especial", ["EREsp"]),
            ("Suspensão de Liminar e de Sentença", ["SLS"]), ("Ação Rescisória", ["AR"]),
            ("Reclamação", ["Rcl"])],
    "TST": [("Recurso de Revista", ["RR"]), ("Agravo de Instrumento em Recurso de Revista", ["AIRR"]),
            ("Recurso de Revista com Agravo", ["RRAg"]), ("Embargos em Recurso de Revista", ["E-RR"]),
            ("Recurso Ordinário", ["RO", "ROT"]), ("Agravo em Recurso de Revista", ["Ag-RR"])],
    "TSE": [("Recurso Especial Eleitoral", ["REspe", "REspEl", "RESPE"]),
            ("Agravo em Recurso Especial Eleitoral", ["AREspe", "AREspEl"]),
            ("Recurso Ordinário", ["RO"]), ("Agravo de Instrumento", ["AI"]),
            ("Mandado de Segurança", ["MS"]), ("Prestação de Contas", ["PC"])],
    "STM": [("Apelação", ["APL", "Ap"]), ("Apelação Criminal", ["APL"]),
            ("Recurso em Sentido Estrito", ["RSE"]), ("Habeas Corpus", ["HC"]),
            ("Embargos Infringentes e de Nulidade", ["EIN", "EI"]), ("Correição Parcial", ["CP"]),
            ("Agravo Interno", ["AgInt", "AgIn"])],
}
#: CATÁLOGO DA BASE (classes que as regras conhecem — `extrair.CLASSES` — e que o
#: treino até o v3 nunca mostrou ao neural). Separado de `CLASSES` para os benchs
#: congelados continuarem reproduzíveis byte a byte: só entra com `p_catalogo > 0`.
CATALOGO = {
    "STF": [("Questão de Ordem", ["QO"]), ("Referendo", ["Referendo"]), ("Pedido de Extensão", ["PExt"]),
            ("Recurso Ordinário em Mandado de Segurança", ["RMS"]), ("Embargos de Divergência", ["EDv", "EDiv"]),
            ("Agravo", ["AG", "Ag"]), ("Recurso Extraordinário", ["RExt"]),
            ("Segundo Agravo Regimental na Reclamação", ["AgR-segundo na Rcl"])],
    "STJ": [("Agravo Regimental no Agravo de Instrumento", ["AgRg no Ag"]),
            ("Embargos de Declaração no Recurso em Mandado de Segurança", ["EDcl no RMS"]),
            ("Embargos de Divergência", ["EDv", "EDiv"]), ("Embargos Infringentes", ["EI"])],
    "TSE": [("Recurso Ordinário Eleitoral", ["ROEl", "RO-El"]), ("Lista Tríplice", ["LT"]),
            ("Tutela Cautelar Antecedente", ["TutCautAnt"]), ("Mandado de Segurança Cível", ["MSCiv"]),
            ("Representação", ["Rep"]), ("Ação de Investigação Judicial Eleitoral", ["AIJE"]),
            ("Recurso Contra Expedição de Diploma", ["RCED", "RcED"]),
            ("Agravo Regimental no Recurso Especial Eleitoral", ["AgR-REspe", "AgR-RESPE", "AgREsp"])],
    "STM": [("Conflito de Jurisdição", ["CJ"]), ("Cautelar Inominada Criminal", ["Cautelar Inominada Criminal"]),
            ("Representação para Declaração de Indignidade/Incompatibilidade", ["RDIO"]),
            ("Embargos Infringentes", ["EI"]), ("Recurso de Embargos", ["Embargos"])],
}
#: cadeia recursal DUPLA (`EDcl no AgRg no REsp`), frequente no STJ
PREFIXOS_DUPLOS = [("Embargos de Declaração no Agravo Regimental", "EDcl no AgRg"),
                   ("Embargos de Declaração nos Embargos de Declaração", "EDcl nos EDcl"),
                   ("Agravo Regimental no Agravo Regimental", "AgRg no AgRg"),
                   ("Embargos de Declaração no Agravo Interno", "EDcl no AgInt")]

#: prefixos recursais (extenso, sigla, conectivo do extenso)
PREFIXOS = [("Agravo Regimental", "AgRg", "no"), ("Agravo Regimental", "AgR", "no"),
            ("Agravo Interno", "AgInt", "no"), ("Embargos de Declaração", "EDcl", "no"),
            ("Embargos de Declaração", "ED", "no"), ("Segundo Agravo Regimental", "AgR", "no")]

RELATORES = [
    "Nancy Andrighi", "Luis Felipe Salomão", "Herman Benjamin", "Og Fernandes", "Assusete Magalhães",
    "Rosa Weber", "Cármen Lúcia", "Dias Toffoli", "Alexandre de Moraes", "Edson Fachin",
    "Luís Roberto Barroso", "Gilmar Mendes", "Flávio Dino", "Cristiano Zanin", "André Mendonça",
    "Maurício Godinho Delgado", "Kátia Magalhães Arruda", "Augusto César Leite de Carvalho",
    "Alexandre Agra Belmonte", "Cláudio Brandão", "Tarcisio Vieira de Carvalho Neto",
    "Henrique Neves da Silva", "Luís Felipe Salomão", "Carmen Lúcia Antunes Rocha",
    "Artur Vidigal de Oliveira", "Péricles Aurélio Lima de Queiroz", "Maria Elizabeth Rocha",
    "Marco Antônio de Farias", "José Coêlho Ferreira", "Odilson Sampaio Benzi",
    "Sebastião Reis Júnior", "Rogerio Schietti Cruz", "Ribeiro Dantas", "Joel Ilan Paciornik",
    "Humberto Martins", "Raul Araújo", "Marco Buzzi", "Antonio Carlos Ferreira", "Moura Ribeiro",
]
#: (sigla, [nomes], último artigo) — o último artigo separa real-possível de inventada
LEIS = [
    ("CF", ["Constituição Federal", "Constituição da República", "CF", "CF/88", "Carta Magna"], 250),
    ("CPC", ["Código de Processo Civil", "CPC", "CPC/2015", "Lei nº 13.105/2015"], 1072),
    ("CDC", ["Código de Defesa do Consumidor", "CDC", "Lei nº 8.078/1990", "Lei 8.078/90"], 119),
    ("CLT", ["Consolidação das Leis do Trabalho", "CLT"], 922),
    ("CE", ["Código Eleitoral", "Lei nº 4.737/1965"], 383),
    ("CC", ["Código Civil", "CC", "CC/2002", "Lei nº 10.406/2002"], 2046),
    ("CPP", ["Código de Processo Penal", "CPP"], 811),
    ("CPM", ["Código Penal Militar", "CPM"], 410),
    ("CPPM", ["Código de Processo Penal Militar", "CPPM"], 718),
    ("LC64", ["Lei Complementar nº 64/1990", "LC 64/90", "Lei Complementar 64"], 28),
    ("L9504", ["Lei nº 9.504/1997", "Lei das Eleições", "Lei 9.504/97"], 107),
    ("L8112", ["Lei nº 8.112/1990"], 253),
    ("CP", ["Código Penal", "CP"], 361),
    ("CTN", ["Código Tributário Nacional", "CTN"], 218),
]
SUMULA_ULTIMA = {"STF": 736, "STJ": 680, "TST": 463, "TSE": 73, "SV": 62}

ANCORAS = [
    "julgado do {T} proferido em {A} pela relatoria de {R}",
    "precedente do {T} de {A}, da relatoria de {R}",
    "acórdão do {T} julgado em {A} sob relatoria de {R}",
    "{CE} do {T}, de {A}, Rel. Min. {R}",
    "{CS} de {A}, Rel. Min. {R}",
    "orientação do {T} firmada em {A} pela relatoria de {R}",
    "{T}, em precedente de {A} da lavra de {R}",
    "decisão do {T} de {A}, relatada por {R}",
    "julgamento do {T} de {A}, de relatoria de {R}",
    "precedente de {A} do {T}, da relatoria de {R}",
    "acórdão do {T} de {A}, Rel. Min. {R}",
    "entendimento do {T} firmado em {A}, relator o Ministro {R}",
    "{CS} do {T} ({A}), Rel. Min. {R}",
]
#: quase-citações: NÃO são referência (política v2): sem número e sem âncora
QUASE = [
    "reiterados precedentes do {T}", "a jurisprudência pacífica desta Corte",
    "o entendimento sumulado sobre a matéria", "o artigo correspondente do {LEI}",
    "a orientação dominante no {T}", "os precedentes invocados pela parte",
    "o referido acórdão", "o recurso especial interposto", "a súmula aplicável à espécie",
    "julgados recentes do {T}", "a decisão agravada", "o acórdão recorrido",
    "precedente firmado em sede de recurso repetitivo", "a tese fixada pelo {T}",
    "o dispositivo legal invocado", "a legislação de regência",
]


def _num_milhar(n: int, pontos: bool = True) -> str:
    return f"{n:,}".replace(",", ".") if pontos else str(n)


def _cnj(rng: random.Random, justica: str, curto: bool) -> str:
    seq = rng.randint(1, 9999) if curto else rng.randint(1000, 9999999)
    s = str(seq) if curto else (f"{seq:07d}" if rng.random() < 0.6 else str(seq))
    tr = {"5": f"{rng.randint(1, 24):02d}", "6": f"{rng.randint(0, 27):02d}", "7": "00"}[justica]
    org = "0000" if justica == "7" else f"{rng.randint(0, 9999):04d}"
    return f"{s}-{rng.randint(10, 99)}.{rng.randint(2005, 2025)}.{justica}.{tr}.{org}"


def numero(rng: random.Random, tribunal: str) -> str:
    if tribunal == "TST":
        return _cnj(rng, "5", curto=rng.random() < 0.6)
    if tribunal == "TSE":
        return _cnj(rng, "6", curto=rng.random() < 0.5)
    if tribunal == "STM":
        return _cnj(rng, "7", curto=False)
    grande = rng.random() < (0.8 if tribunal == "STJ" else 0.5)
    n = rng.randint(1_000_000, 2_999_999) if grande else rng.randint(1_000, 99_999)
    return _num_milhar(n, pontos=rng.random() < 0.75)


def _uf(rng: random.Random, uf: str) -> str:
    return rng.choice([f"/{uf}", f"/{uf}", f"-{uf}", f" - {uf}", f" ({uf})", f"/ {uf}", ""])


def _nro(rng: random.Random) -> str:
    return rng.choice(["", "", "nº ", "n. ", "n° ", "N° ", "No ", "nº. "])


def classe_e_sigla(rng: random.Random, tribunal: str) -> tuple[str, str]:
    ext, siglas = rng.choice(CLASSES[tribunal])
    sig = rng.choice(siglas)
    if rng.random() < 0.35:
        pe, ps, con = rng.choice(PREFIXOS)
        artigo = "na" if ext.split()[0] in ("Reclamação", "Apelação", "Ação", "Petição", "Arguição",
                                             "Suspensão", "Prestação", "Correição") else "no"
        ext = f"{pe} {artigo} {ext}"
        sig = f"{ps} {artigo} {sig}" if rng.random() < 0.7 else f"{ps}-{sig}"
    return ext, sig


def classe_do_catalogo(rng: random.Random, tribunal: str) -> tuple[str, str]:
    """Classe do CATÁLOGO da base, às vezes com cadeia recursal dupla (STJ)."""
    if tribunal == "STJ" and rng.random() < 0.4:
        pe, ps = rng.choice(PREFIXOS_DUPLOS)
        ext, sigs = rng.choice(CLASSES["STJ"][:3])
        return f"{pe} no {ext}", f"{ps} no {rng.choice(sigs)}"
    ext, sigs = rng.choice(CATALOGO[tribunal])
    return ext, rng.choice(sigs)


def ident(rng: random.Random, tribunal: str | None = None, *, numero_fixo: str | None = None,
          classe: tuple[str, str] | None = None, uf: str | None = None,
          p_catalogo: float = 0.0) -> dict:
    """Julgado com número (real ou inventado — isso é o índice que decide)."""
    t = tribunal or rng.choice(list(TRIBUNAIS))
    if classe is None and p_catalogo and t in CATALOGO and rng.random() < p_catalogo:
        classe = classe_do_catalogo(rng, t)
    ext, sig = classe or classe_e_sigla(rng, t)
    n = numero_fixo or numero(rng, t)
    u = _uf(rng, uf or rng.choice(UFS)) if t in ("STF", "STJ", "TSE", "STM") else ""
    r = rng.random()
    if t == "TST" and r < 0.55:
        s = f"TST-{sig.replace(' ', '-')}-{n}"
        if rng.random() < 0.2:
            s = f"processo nº {s}"
    elif r < 0.30:
        cls = ext if rng.random() < 0.8 else ext.upper()
        s = f"{cls} {_nro(rng)}{n}{u}"
    else:
        s = f"{sig} {_nro(rng)}{n}{u}"
    if numero_fixo is None and rng.random() < 0.06:  # tema (só no treino: não tem id na base)
        s = rng.choice([f"Tema {rng.randint(1, 1400)} da repercussão geral",
                        f"Tema {rng.randint(1, 1300)}/STF", f"Tema Repetitivo {rng.randint(1, 1250)} do STJ"])
    return {"texto": s, "familia": "IDENT", "laya": "COMPLETA", "tribunal": t}


#: FORMAS SÓ-REGRAS (treino em conjunto). Classes que as regras conhecem
#: (`extrair.CLASSES`; conferido em tests/test_conjunto.py) e que NÃO estão em
#: `CLASSES`/`PREFIXOS` acima. No treino do detector a cabeça B não recebe
#: supervisão nelas (rótulo ignorado) e a cabeça A só recebe quando a regra
#: marcou o trecho: quem as encontra é a regra, e a A aprende a CONSERTAR a borda
#: dela (número quebrado pelo OCR). É o que torna o conjunto necessário.
SO_REGRAS = {
    "STF": ["Recurso Extraordinário com Agravo", "Ação Cautelar", "AC", "Revisão Criminal", "RvC",
            "Suspensão de Liminar", "SL", "Questão de Ordem na Ação Penal", "QO na AP", "STA",
            "Agravo Regimental em Suspensão de Liminar"],
    "STJ": ["Embargos de Divergência em Agravo em Recurso Especial", "EAREsp", "EDcl nos EAREsp",
            "AgRg no Ag", "Agravo Interno nos Embargos de Divergência em Recurso Especial",
            "Ag. Reg. no Rec. Esp.", "Emb. Decl. no Ag. Reg.", "AgInt nos EDcl no AREsp"],
    "STM": ["Embargos de Declaração Criminal", "Habeas Corpus Criminal", "Agravo Interno Criminal"],
    "TST": ["ARR", "AgARR"],
}


def ident_so_regras(rng: random.Random, tribunal: str | None = None, *,
                    numero_fixo: str | None = None, uf: str | None = None) -> dict:
    """Julgado com classe SÓ-REGRAS. `corte` = onde começa o número (o ruído do
    número, quando houver, só atinge dali em diante)."""
    t = tribunal if tribunal in SO_REGRAS else rng.choice(list(SO_REGRAS))
    forma = rng.choice(SO_REGRAS[t])
    n = numero_fixo or numero(rng, t)
    u = _uf(rng, uf or rng.choice(UFS)) if t in ("STF", "STJ", "STM") else ""
    cabeca = f"{forma} {_nro(rng)}"
    return {"texto": cabeca + n + u, "familia": "IDENT", "laya": "COMPLETA", "tribunal": t,
            "so_regras": True, "corte": len(cabeca)}


def _artigo(rng: random.Random, n: int) -> str:
    base = _num_milhar(n) if n >= 1000 and rng.random() < 0.7 else str(n)
    if n < 10:
        base += rng.choice(["º", "º", "o", "°", ""])
    extra = rng.choice(["", "", "", ", caput", f", § {rng.randint(1, 5)}º",
                        f", inciso {rng.choice(['I', 'II', 'IV', 'IX', 'LV', 'XXIX'])}",
                        f", {rng.choice(['I', 'III', 'LV', 'XXXV'])}",
                        f", § {rng.randint(1, 3)}º, alínea \"{rng.choice('abcd')}\""])
    art = rng.choice(["art.", "art.", "artigo", "Art.", "art", "ARTIGO"])
    return f"{art} {base}{extra}"


def norma(rng: random.Random, *, artigo: int | None = None, lei: str | None = None,
          sumula: tuple[str, int, bool] | None = None) -> dict:
    # súmula aleatória SÓ quando nada foi pedido: com artigo/lei fixos (bench, id
    # real) sortear uma súmula rotulava como `real` uma súmula inexistente.
    if sumula or (artigo is None and lei is None and rng.random() < 0.3):
        t, n, vinc = sumula or (rng.choice(list(SUMULA_ULTIMA)), rng.randint(1, 999), False)
        if t == "SV":
            t, vinc = "STF", True
        if vinc:
            s = rng.choice([f"Súmula Vinculante {n}", f"Súmula Vinculante nº {n}", f"SV {n}",
                            f"enunciado {n} da Súmula Vinculante"])
        else:
            tt = t if rng.random() < 0.8 else TRIBUNAIS[t]
            s = rng.choice([f"Súmula {n} do {tt}", f"Súmula nº {n} do {tt}", f"Súm. {n}/{t}",
                            f"SÚMULA {n} DO {t}", f"Súmula {n}/{t}", f"enunciado {n} da Súmula do {tt}",
                            f"verbete nº {n} da Súmula do {tt}"])
        return {"texto": s, "familia": "NORMA", "laya": "COMPLETA"}
    sigla, nomes, ultimo = next(l for l in LEIS if l[0] == lei) if lei else rng.choice(LEIS)
    n = artigo or rng.randint(1, ultimo + 300)
    nome = rng.choice(nomes)
    prep = "da" if nome.split()[0] in ("Constituição", "Consolidação", "Lei", "CF", "CF/88", "CLT",
                                       "Carta", "LC") else "do"
    return {"texto": f"{_artigo(rng, n)} {prep} {nome}", "familia": "NORMA", "laya": "COMPLETA"}


def norma_sem_lei(rng: random.Random) -> dict:
    """`art. 14 desta Lei`: referência sem diploma -> INCOMPLETA (política da pipeline)."""
    s = rng.choice([f"art. {rng.randint(1, 300)} desta Lei", f"artigo {rng.randint(1, 99)} da referida lei",
                    f"art. {rng.randint(2, 99)} do mesmo diploma", f"art. {rng.randint(1, 50)} deste Código"])
    return {"texto": s, "familia": "NORMA", "laya": "INCOMPLETA"}


def generica(rng: random.Random, *, tribunal: str | None = None, ano: int | None = None,
             relator: str | None = None) -> dict:
    t = tribunal or rng.choice(list(TRIBUNAIS))
    ext, sig = classe_e_sigla(rng, t)
    tt = t if rng.random() < 0.75 else TRIBUNAIS[t]
    rel = relator or rng.choice(RELATORES)
    if rng.random() < 0.3:
        rel = rel.upper()
    s = rng.choice(ANCORAS).format(T=tt, A=ano or rng.randint(2005, 2026), R=rel, CE=ext, CS=sig)
    return {"texto": s, "familia": "GENER", "laya": "INCOMPLETA", "tribunal": t}


def quase(rng: random.Random) -> dict:
    s = rng.choice(QUASE).format(T=rng.choice(list(TRIBUNAIS)), LEI=rng.choice(["CPC", "Código Civil", "CLT"]))
    return {"texto": s, "familia": "O", "laya": "NAO_REF"}


def aleatoria(rng: random.Random, p_so_regras: float = 0.0, p_catalogo: float = 0.0) -> dict:
    """Mistura na proporção aproximada do gabarito oficial, com quase-citações.
    `p_so_regras`: fração dos julgados com classe SÓ-REGRAS (treino em conjunto).
    `p_catalogo`: fração dos julgados com classe do CATÁLOGO da base (treino v4)."""
    r = rng.random()
    if r < 0.50 and rng.random() < p_so_regras:
        return ident_so_regras(rng)
    if r < 0.50:
        return ident(rng, p_catalogo=p_catalogo) if p_catalogo else ident(rng)
    if r < 0.70:
        return norma(rng)
    if r < 0.73:
        return norma_sem_lei(rng)
    if r < 0.88:
        return generica(rng)
    return quase(rng)
