"""Os treze detectores de causa: cada um dispara no caso certo e fica quieto no errado.

Um detector de categoria que dispara demais e pior do que nenhum: ele nao
erra o total (o total nao depende dele), ele erra a **atribuicao**, e o efeito
e uma tabela em que toda categoria tem a taxa media do corpus e ninguem
percebe que ela parou de discriminar.

Por isso cada teste aqui tem os dois lados -- o positivo e o negativo -- e por
isso `test_categorias_nao_disparam_no_texto_neutro` existe: uma citacao limpa,
curta, no meio do documento, nao pode acender nada.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI / "solucao"))
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))

from erros import CATEGORIAS, Ficha, SISTEMAS, categorias_de, tabular  # noqa: E402

#: Um documento com cabecalho e corpo, para que `cabecalho` tenha onde falhar.
DOC = ("PODER JUDICIARIO\nAutos 0001234-55.2020.8.07.0001\n\n"
       + "corpo neutro. " * 40 + "\nEMENTA\n" + "texto do voto. " * 60)
CORPO = DOC.index("EMENTA") + 20


def _f(trecho: str, *, doc: str = DOC, inicio: int | None = None, **kw) -> Ficha:
    """Uma ficha cujo `trecho` de fato ocorre no documento, como no dado real."""
    texto = doc if trecho in doc else doc[:CORPO] + trecho + doc[CORPO:]
    i = inicio if inicio is not None else texto.index(trecho)
    return Ficha(doc="d1", texto=texto, inicio=i, fim=i + len(trecho),
                 trecho=trecho, **kw)


# ------------------------------------------------------- um a um, com o oposto
def test_subtoken_quebrado_exige_dois_pedacos_crus():
    f = _f("REsp 1.111.111/SP")
    assert "subtoken_quebrado" not in categorias_de(
        Ficha(**{**f.__dict__, "crus": [(f.inicio, f.fim)]}))
    partido = Ficha(**{**f.__dict__,
                       "crus": [(f.inicio, f.inicio + 4), (f.inicio + 5, f.fim)]})
    assert "subtoken_quebrado" in categorias_de(partido)


def test_incompleta_generica_pela_classe_ou_pela_ausencia_de_numero():
    assert "incompleta_generica" in categorias_de(
        _f("julgado do STM proferido em recente decisao"))
    assert "incompleta_generica" in categorias_de(
        _f("REsp 1.111.111/SP", classe_de_ouro="incompleta"))
    assert "incompleta_generica" not in categorias_de(_f("REsp 1.111.111/SP"))


def test_ocr_dispara_em_dano_de_digitalizacao_e_nao_em_texto_limpo():
    assert "ocr" in categorias_de(_f("REsp 1l1.111/SP", doc="A B C D E limpo"))
    assert "ocr" not in categorias_de(_f("REsp 1.111.111/SP"))


def test_alias_de_classe_processual():
    assert "alias_classe_processual" in categorias_de(_f("AgRg no AREsp 900.000"))
    assert "alias_classe_processual" in categorias_de(_f("RE 1.111.111"))
    assert "alias_classe_processual" not in categorias_de(_f("Sumula 443 do STJ"))


def test_sufixo_de_uf_nao_e_classe_processual():
    """O bug herdado: `a?g?r?e?sp` casa o `sp` nu, e todo `/SP` virava classe."""
    assert "alias_classe_processual" not in categorias_de(_f("1.111.111/SP"))
    assert "alias_classe_processual" not in categorias_de(_f("9.999/sp"))


def test_sigla_curta_so_vale_em_caixa_alta():
    """`ai`, `cc` e `re` em minuscula sao palavra comum, nao classe."""
    assert "alias_classe_processual" not in categorias_de(
        _f("decisao que ai se le, cc o que consta"))
    assert "alias_classe_processual" in categorias_de(_f("AI 900.000"))


def test_cnj_so_na_numeracao_unica():
    assert "cnj" in categorias_de(_f("7000592-58.2025.7.00.0000"))
    assert "cnj" not in categorias_de(_f("REsp 1.111.111/SP"))


def test_abreviacao_de_tribunal():
    assert "abreviacao_tribunal" in categorias_de(_f("Sumula 443 do STJ"))
    assert "abreviacao_tribunal" in categorias_de(_f("acordao do TJ-DF de 2020"))
    assert "abreviacao_tribunal" not in categorias_de(
        _f("acordao do Superior Tribunal por extenso"))


def test_source_x_external_reconhece_o_numero_do_proprio_processo():
    """O numero que aparece no cabecalho e o do proprio caso, nao um precedente."""
    assert "source_x_external" in categorias_de(_f("0001234-55.2020.8.07.0001"))
    assert "source_x_external" not in categorias_de(_f("9999999-99.2019.8.26.0100"))


def test_lei_x_caso_e_discordancia_de_tipo_e_nao_de_borda():
    base = dict(tipo_de_ouro="jurisprudencia")
    assert "lei_x_caso" in categorias_de(
        _f("Sumula 443 do STJ", tipos_previstos={"lei"}, **base))
    assert "lei_x_caso" not in categorias_de(
        _f("Sumula 443 do STJ", tipos_previstos={"jurisprudencia"}, **base))
    assert "lei_x_caso" not in categorias_de(
        _f("Sumula 443 do STJ", tipos_previstos=set(), **base))


def test_metadado_na_ficha_bibliografica():
    assert "metadado" in categorias_de(_f("REsp 1.111/SP, Rel. Min. Fulano"))
    assert "metadado" not in categorias_de(_f("REsp 1.111.111/SP"))


def test_enumeracao_depende_da_distancia_ate_a_vizinha():
    f = _f("REsp 1.111.111/SP")
    perto = Ficha(**{**f.__dict__, "vizinhos": [(f.fim + 5, f.fim + 20)]})
    longe = Ficha(**{**f.__dict__, "vizinhos": [(f.fim + 500, f.fim + 520)]})
    assert "enumeracao" in categorias_de(perto)
    assert "enumeracao" not in categorias_de(longe)


def test_cabecalho_e_antes_do_primeiro_marco():
    assert "cabecalho" in categorias_de(_f("0001234-55.2020.8.07.0001"))
    assert "cabecalho" not in categorias_de(
        _f("REsp 1.111.111/SP", inicio=len(DOC) - 30, doc=DOC + "REsp 1.111.111/SP"))


def test_espaco_dispara_na_quebra_de_linha_dentro_do_span():
    assert "espaco" in categorias_de(_f("Sumula 935\ndo STF"))
    assert "espaco" in categorias_de(_f("Sumula  935 do STF"))
    assert "espaco" not in categorias_de(_f("Sumula 935 do STF"))


def test_mencao_duplicada_conta_a_repeticao_no_documento():
    doc = "citado o REsp 1.111.111/SP e depois de novo o REsp 1.111.111/SP."
    assert "mencao_duplicada" in categorias_de(_f("1.111.111/SP", doc=doc))
    unico = "citado o REsp 1.111.111/SP uma vez so."
    assert "mencao_duplicada" not in categorias_de(_f("1.111.111/SP", doc=unico))


def test_categorias_nao_disparam_no_texto_neutro():
    """Um identificador nu no meio do corpo nao pode acender nada.

    `REsp 1.111.111/SP` **nao** serve de controle: `REsp` e alias de classe
    processual, e a categoria dispara com razao. O controle tem que ser o
    numero sozinho.
    """
    doc = DOC + " 1.111.111/SP "
    f = _f("1.111.111/SP", doc=doc, inicio=len(DOC) + 1)
    assert categorias_de(f) == set()


def test_toda_categoria_do_vocabulario_e_alcancavel():
    """Se um nome da tabela nao tem detector, a linha existe e nunca enche."""
    vistas: set[str] = set()
    f = _f("REsp 1.111.111/SP")
    exemplos = [
        Ficha(**{**f.__dict__, "crus": [(f.inicio, f.inicio + 2),
                                        (f.inicio + 3, f.fim)]}),
        _f("julgado do STM sem numero"),
        _f("REsp 1l1.111/SP", doc="limpo"),
        _f("AgRg no AREsp 900.000"),
        _f("7000592-58.2025.7.00.0000"),
        _f("Sumula 443 do STJ"),
        _f("0001234-55.2020.8.07.0001"),
        _f("Sumula 443 do STJ", tipo_de_ouro="jurisprudencia",
           tipos_previstos={"lei"}),
        _f("REsp 1.111/SP, Rel. Min. Fulano"),
        Ficha(**{**f.__dict__, "vizinhos": [(f.fim + 5, f.fim + 20)]}),
        _f("Sumula 935\ndo STF"),
        _f("1.111.111/SP", doc="REsp 1.111.111/SP e REsp 1.111.111/SP"),
    ]
    for e in exemplos:
        vistas |= categorias_de(e)
    assert set(CATEGORIAS) - vistas == set()


# ---------------------------------------------------------------------- tabela
def _item(cats: set[str], **achou) -> dict:
    base = {s: False for s in SISTEMAS}
    base.update(achou)
    return {"id": "x", "trecho": "t", "categorias": cats, "achou": base}


def test_total_da_tabela_e_o_corpus_inteiro():
    itens = [_item({"cnj"}, RULES=True), _item(set()), _item({"cnj", "espaco"})]
    linhas = {l["categoria"]: l for l in tabular("teste", itens)}
    assert linhas["TOTAL"]["n_citacoes"] == 3
    assert linhas["TOTAL"]["fracao_do_ouro"] == 1.0
    assert linhas["TOTAL"]["recall_rules"] == pytest.approx(1 / 3, abs=1e-4)


def test_as_colunas_podem_somar_mais_que_o_total_porque_e_multirrotulo():
    itens = [_item({"cnj", "espaco", "metadado"})]
    linhas = {l["categoria"]: l for l in tabular("teste", itens)}
    soma = sum(linhas[c]["n_citacoes"] for c in CATEGORIAS)
    assert soma == 3 > linhas["TOTAL"]["n_citacoes"] == 1


def test_sem_categoria_pega_exatamente_o_que_nenhum_detector_pegou():
    itens = [_item({"cnj"}), _item(set()), _item(set())]
    linhas = {l["categoria"]: l for l in tabular("teste", itens)}
    assert linhas["sem_categoria"]["n_citacoes"] == 2


def test_categoria_vazia_reporta_none_e_nao_zero():
    """Recall 0,0000 numa categoria vazia se leria como 'falha total'."""
    linhas = {l["categoria"]: l for l in tabular("teste", [_item({"cnj"})])}
    assert linhas["ocr"]["n_citacoes"] == 0
    assert linhas["ocr"]["recall_rules"] is None


# ---------------------------------------------------------------------- REGRA 0
def test_clusters_recusam_a_metade_lacrada():
    import erros
    with pytest.raises(ValueError, match="REGRA 0"):
        erros.itens_bracis(parte="lacrado")
