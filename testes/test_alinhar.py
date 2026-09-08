"""O alinhamento conserta o estilhaco -- sem colar o que nao e a mesma citacao.

Cada passo aqui pode inflar o recall por engano, e um recall inflado por
pos-processamento seria pior do que o numero baixo original: o numero baixo ao
menos era honesto. Estes testes existem para prender as tres formas de inflar:
colar citacoes vizinhas, engolir texto corrido a esquerda, e crescer sem
limite.
"""
from __future__ import annotations

import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI / "solucao"))

from alinhar import MAX_SPAN, Span, aplicar, artigo, costurar, rubrica  # noqa: E402


def _s(t: str, sub: str, rotulo: str, ocorrencia: int = 0) -> Span:
    i = -1
    for _ in range(ocorrencia + 1):
        i = t.index(sub, i + 1)
    return Span(i, i + len(sub), rotulo, sub)


# --------------------------------------------------------------- costurar
def test_costura_numero_estilhacado():
    """O caso real: um CNJ em 8 pedacos com rotulo alternado."""
    t = "RSE nº 7000592-58.2025.7.00.0000/DF julgado hoje"
    pedacos = [
        _s(t, "7000", "EXTERNAL_CASE"), _s(t, "592", "SOURCE_CASE"),
        _s(t, "-", "EXTERNAL_CASE"), _s(t, "58", "SOURCE_CASE"),
        _s(t, "2025", "SOURCE_CASE"), _s(t, ".7.00.0000", "SOURCE_CASE"),
        _s(t, "DF", "EXTERNAL_CASE"),
    ]
    fora = costurar(pedacos, t)
    assert len(fora) == 1
    assert fora[0].texto == "7000592-58.2025.7.00.0000/DF"


def test_nao_cola_duas_citacoes_separadas_por_conectivo():
    t = "REsp 111.111/SP e REsp 222.222/RJ"
    fora = costurar([_s(t, "111.111/SP", "EXTERNAL_CASE"),
                     _s(t, "222.222/RJ", "EXTERNAL_CASE")], t)
    assert len(fora) == 2, [f.texto for f in fora]


def test_nao_cola_atraves_de_palavra():
    t = "1.111 conforme 2.222"
    assert len(costurar([_s(t, "1.111", "EXTERNAL_CASE"),
                         _s(t, "2.222", "EXTERNAL_CASE")], t)) == 2


def test_costura_respeita_o_teto():
    t = "A" + "1" * (MAX_SPAN + 40)
    pedacos = [Span(i, i + 1, "EXTERNAL_CASE", "1")
               for i in range(1, MAX_SPAN + 40)]
    fora = costurar(pedacos, t)
    assert len(fora) > 1
    assert all(f.fim - f.inicio <= MAX_SPAN for f in fora)


def test_rotulo_dominante_por_caractere_e_deterministico():
    t = "abcdefghij"
    p = [Span(0, 1, "EXTERNAL_CASE", "a"), Span(1, 9, "SOURCE_CASE", "bcdefghi")]
    assert costurar(p, t)[0].rotulo == "SOURCE_CASE"
    assert costurar(list(reversed(p)), t)[0].rotulo == "SOURCE_CASE"


def test_rotulo_nao_costuravel_fica_intacto():
    t = "Dr. Fulano 1.111/SP"
    fora = costurar([_s(t, "Fulano", "PROFESSIONAL"),
                     _s(t, "1.111/SP", "EXTERNAL_CASE")], t)
    assert {f.rotulo for f in fora} == {"PROFESSIONAL", "EXTERNAL_CASE"}


# ---------------------------------------------------------------- rubrica
def test_rubrica_alcanca_o_nome_da_peca():
    t = "Vistos. Agravo em Recurso Especial nº 1.708.000/SP, relatado."
    fora = rubrica([_s(t, "1.708.000/SP", "EXTERNAL_CASE")], t)
    assert fora[0].texto == "Agravo em Recurso Especial nº 1.708.000/SP"


def test_rubrica_nao_atravessa_paragrafo():
    t = "Recurso Especial\n\nnº 1.111/SP"
    fora = rubrica([_s(t, "1.111/SP", "EXTERNAL_CASE")], t)
    assert "Recurso Especial" not in fora[0].texto


def test_rubrica_nao_engole_texto_corrido():
    t = "julgou procedente o pedido formulado 1.111/SP"
    fora = rubrica([_s(t, "1.111/SP", "EXTERNAL_CASE")], t)
    assert fora[0].texto == "1.111/SP"


# ----------------------------------------------------------------- artigo
def test_artigo_alcanca_o_dispositivo():
    t = "nos termos do art. 373, I, do CPC."
    assert artigo([_s(t, "CPC", "LAW")], t)[0].texto == "art. 373, I, do CPC"


def test_artigo_ignora_lei_sem_dispositivo():
    t = "segundo o CPC nada disso"
    assert artigo([_s(t, "CPC", "LAW")], t)[0].texto == "CPC"


def test_artigo_nao_mexe_em_jurisprudencia():
    t = "art. 5 do REsp 1.111/SP"
    fora = artigo([_s(t, "1.111/SP", "EXTERNAL_CASE")], t)
    assert fora[0].texto == "1.111/SP"


# ---------------------------------------------------------------- aplicar
def test_sem_passos_e_identidade():
    t = "REsp 1.111/SP"
    p = [_s(t, "1.111/SP", "EXTERNAL_CASE")]
    assert [(s.inicio, s.fim, s.rotulo) for s in aplicar(p, t, [])] == \
           [(p[0].inicio, p[0].fim, p[0].rotulo)]


def test_aplicar_e_idempotente():
    t = "Agravo em Recurso Especial nº 1.708.000/SP e art. 373 do CPC"
    p = [_s(t, "1.708.000", "EXTERNAL_CASE"), _s(t, "SP", "EXTERNAL_CASE"),
         _s(t, "CPC", "LAW")]
    passos = ["costurar", "rubrica", "artigo"]
    uma = aplicar(p, t, passos)
    duas = aplicar(uma, t, passos)
    assert [(s.inicio, s.fim) for s in uma] == [(s.inicio, s.fim) for s in duas]


def test_origem_nao_altera_spans():
    t = "REsp 1.111/SP"
    p = [_s(t, "1.111/SP", "SOURCE_CASE")]
    assert [(s.inicio, s.fim) for s in aplicar(p, t, ["origem"])] == \
           [(p[0].inicio, p[0].fim)]


def test_texto_do_span_confere_com_o_documento():
    """Invariante que a avaliacao inteira depende: `texto[a:b] == span.texto`."""
    t = "Vistos. Agravo em Recurso Especial nº 1.708.000/SP, e art. 373 do CPC."
    p = [_s(t, "1.708.000", "EXTERNAL_CASE"), _s(t, "SP", "EXTERNAL_CASE"),
         _s(t, "CPC", "LAW")]
    for s in aplicar(p, t, ["costurar", "rubrica", "artigo"]):
        assert t[s.inicio:s.fim] == s.texto
