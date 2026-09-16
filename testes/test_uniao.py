"""As seis politicas sao aritmetica, e a aritmetica tem tres jeitos de mentir.

1. Casar muitos-para-um: uma previsao larga creditada por duas citacoes de
   ouro vizinhas. O recall sobe sem que nada tenha sido detectado a mais, e a
   precisao fica indefinida.
2. Contar caractere duas vezes: um trecho coberto por duas previsoes
   sobrepostas faz `fracao_texto_removido` passar de 1,0.
3. O diagnostico de sumula mover span. Se ele mexer em borda, ele deixa de ser
   "so troca o tipo" e a comparacao com RULES perde o sentido.

Cada teste aqui prende uma dessas. Nenhum precisa do modelo nem do cache: o
que esta sob teste e a combinacao e a contagem, e um numero errado sai delas
com o cache perfeito.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI / "solucao"))
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))

from uniao import (  # noqa: E402
    Deteccao, _duplica, _exclusivos, _fundir, _leitura, _toca, _veredito,
    casar, combinar, iou, medir_politica, spans_das_regras,
)


@dataclass(frozen=True)
class Ouro:
    """O minimo de `gabarito.Citacao` que a medicao toca."""
    inicio: int
    fim: int
    tipo: str
    classificacao: str = "real"
    documento_id: str = "d1"
    citacao_id: str = "g1"


def _d(a: int, b: int, tipo: str = "jurisprudencia", origem: str = "regras",
       escore: float = 1.0) -> Deteccao:
    return Deteccao(a, b, tipo, origem, "X", "t" * (b - a), escore)


# ------------------------------------------------------------------ geometria
def test_iou_e_zero_para_disjuntos_e_para_encostados():
    assert iou((0, 10), (20, 30)) == 0.0
    assert iou((0, 10), (10, 20)) == 0.0


def test_fundir_nao_conta_caractere_duas_vezes():
    """Sem isto, 'texto removido' passa de 100% e o overmask fica sem escala."""
    assert _fundir([(0, 10), (5, 20)]) == [(0, 20)]
    assert sum(b - a for a, b in _fundir([(0, 10), (5, 20)])) == 20


def test_fundir_preserva_intervalos_separados():
    assert _fundir([(0, 5), (10, 15)]) == [(0, 5), (10, 15)]


# -------------------------------------------------------------------- casar
def test_casamento_e_um_para_um():
    """Uma previsao larga NAO pode ser creditada por duas citacoes vizinhas."""
    ouro = [Ouro(0, 10, "jurisprudencia", citacao_id="g1"),
            Ouro(10, 20, "jurisprudencia", citacao_id="g2")]
    larga = _d(0, 20)
    pares, sem_g, sem_p = casar(ouro, [larga])
    assert len(pares) <= 1
    assert len(sem_g) >= 1
    assert len(pares) + len(sem_p) == 1


def test_casamento_exige_o_tipo_bater():
    ouro = [Ouro(0, 10, "jurisprudencia")]
    pares, sem_g, _ = casar(ouro, [_d(0, 10, "lei")])
    assert pares == [] and sem_g == [0]


def test_casamento_e_deterministico_no_empate():
    """Empate resolvido por ordem de `set` faria o numero mudar entre corridas."""
    ouro = [Ouro(0, 10, "jurisprudencia")]
    preds = [_d(0, 10), _d(0, 10)]
    primeiro = casar(ouro, preds)
    for _ in range(20):
        assert casar(ouro, list(preds)) == primeiro


# ---------------------------------------------------------------- combinar
def test_intersecao_e_subconjunto_das_regras():
    regras = [_d(0, 10), _d(50, 60)]
    transf = [_d(0, 10, origem="transformer")]
    fora = combinar("INTERSECTION", regras, transf)
    assert all(s in regras for s in fora)
    assert len(fora) == 1


def test_uniao_contem_as_regras_e_descarta_o_duplicado():
    regras = [_d(0, 10)]
    transf = [_d(0, 10, origem="transformer"), _d(50, 60, origem="transformer")]
    fora = combinar("UNION", regras, transf)
    assert regras[0] in fora
    assert len(fora) == 2, "o span duplicado do transformer deveria ter saido"


def test_conf_com_tau_zero_e_a_uniao_e_com_tau_alto_e_so_as_regras():
    regras = [_d(0, 10)]
    transf = [_d(50, 60, origem="transformer", escore=0.7)]
    assert combinar("RULES+CONF", regras, transf, 0.0) == \
           combinar("UNION", regras, transf)
    assert combinar("RULES+CONF", regras, transf, 1.01) == regras


def test_fallback_so_entra_onde_as_regras_nao_encostaram():
    regras = [_d(0, 10)]
    # Sobrepoe por 1 caractere: IoU baixo, mas encostou.
    encosta = _d(9, 40, origem="transformer")
    longe = _d(50, 60, origem="transformer")
    fora = combinar("RULES+FALLBACK", regras, [encosta, longe])
    assert encosta not in fora and longe in fora


def test_duplica_e_toca_nao_sao_a_mesma_coisa():
    base = [_d(0, 10)]
    quase = _d(9, 40, origem="transformer")
    assert _toca(quase, base) and not _duplica(quase, base)


def test_politica_desconhecida_levanta():
    with pytest.raises(ValueError):
        combinar("MEDIA_PONDERADA", [], [])


# --------------------------------------------------------------- metricas
def _dados_minimos():
    texto = "x" * 100
    ouro = [Ouro(0, 10, "jurisprudencia", citacao_id="g1"),
            Ouro(50, 60, "jurisprudencia", citacao_id="g2")]
    return [{"doc": "d1", "texto": texto, "ouro": ouro,
             "regras": [_d(0, 10)], "transformer": [_d(50, 60, origem="transformer")],
             "crus": []}]


def test_recall_precisao_e_f1_fecham():
    m = medir_politica(_dados_minimos(), "RULES")
    assert (m["vp"], m["fp"], m["fn"]) == (1, 0, 1)
    assert m["recall"] == 0.5 and m["precisao_contra_gabarito_nao_exaustivo"] == 1.0
    assert m["f1"] == pytest.approx(2 / 3, abs=1e-4)


def test_vazamento_de_caractere_e_de_documento():
    """RULES cobre 10 dos 20 caracteres de ouro, e o documento vaza."""
    m = medir_politica(_dados_minimos(), "RULES")
    assert m["vazamento_char"] == 0.5
    assert m["vazamento_doc"] == 1.0        # a citacao g2 ficou com zero cobertura
    assert m["docs_contaminados"] == 1.0


def test_uniao_zera_o_vazamento_deste_caso():
    m = medir_politica(_dados_minimos(), "UNION")
    assert m["vazamento_char"] == 0.0 and m["vazamento_doc"] == 0.0
    assert m["recall"] == 1.0


def test_overmask_nao_conta_o_que_esta_dentro_do_ouro():
    m = medir_politica(_dados_minimos(), "RULES")
    assert m["overmask_char"] == 0.0
    assert m["fracao_texto_removido"] == 0.1


def test_fracao_removida_nunca_passa_de_um():
    """Duas previsoes sobrepostas nao podem apagar mais do que o documento."""
    d = _dados_minimos()
    d[0]["regras"] = [_d(0, 100), _d(0, 100), _d(20, 80)]
    m = medir_politica(d, "RULES")
    assert m["fracao_texto_removido"] <= 1.0


# ------------------------------------------------- diagnostico e leitura
def test_sumula_como_jurisprudencia_nao_move_nenhum_span():
    """O diagnostico so pode trocar `tipo`. Se mover borda, nao e diagnostico."""
    texto = ("Aplica-se a Sumula 443 do STJ ao caso, nos termos do art. 5 da "
             "Lei 8.078/90 e do REsp 1.111.111/SP.")
    antes = spans_das_regras(texto)
    depois = spans_das_regras(texto, sumula_e_jurisprudencia=True)
    assert [(s.inicio, s.fim) for s in antes] == [(s.inicio, s.fim) for s in depois]
    assert [s.rotulo for s in antes] == [s.rotulo for s in depois]
    assert any(a.tipo != b.tipo for a, b in zip(antes, depois)), \
        "nenhuma sumula trocou de tipo; o texto de teste nao exercita o passo"


def test_veredito_separa_taxonomia_de_fronteira_e_de_nao_detectado():
    c = Ouro(0, 20, "jurisprudencia")
    assert _veredito(c, None, 0.0) == "nao_detectado"
    assert _veredito(c, _d(0, 20, "lei"), 1.0) == "taxonomia"
    assert _veredito(c, _d(0, 20, "jurisprudencia"), 1.0) == "casamento_um_para_um"
    assert _veredito(c, _d(0, 6, "jurisprudencia"), 0.3) == "fronteira"


def test_exclusivos_da_zero_quando_uma_politica_contem_as_outras():
    """O zero da coluna `excl` e estrutural, e o teste declara isso."""
    medidas = {
        "A": {"_achados": {("d", "g1")}, "_perdidos": set(), "vp": 1, "fn": 0},
        "TUDO": {"_achados": {("d", "g1"), ("d", "g2")}, "_perdidos": set(),
                 "vp": 2, "fn": 0},
    }
    assert _exclusivos(medidas)["A"] == 0
    assert _exclusivos(medidas)["TUDO"] == 1


def test_leitura_ignora_politica_que_emite_a_mesma_saida():
    """RULES+CONF no tau otimo e RULES; compara-las mediria zero e nao empate."""
    def m(f1, vp, fp, fn, n):
        return {"f1": f1, "vp": vp, "fp": fp, "fn": fn, "n_spans_emitidos": n,
                "recall": vp / (vp + fn)}
    medidas = {"RULES": m(0.9, 9, 1, 1, 10),
               "RULES+CONF": m(0.9, 9, 1, 1, 10),
               "UNION": m(0.8, 10, 5, 0, 15)}
    l = _leitura(medidas, [{"tau": 1.0, "n_spans_emitidos": 10, "f1": 0.9}], 1.0)
    assert l["campeao_em_f1"] == "RULES"
    assert l["segundo_distinto"] == "UNION"
    assert l["empatam_por_construcao"] == ["RULES+CONF"]
    assert l["campeao_em_recall"] == "UNION"


def test_a_premissa_do_diagnostico_de_sumula_continua_valendo():
    """Trocar `tipo` da sumula so e seguro se nenhuma citacao `lei` for sumula.

    Se um dia o gabarito trouxer uma sumula anotada como `tipo = lei`, a troca
    passa a quebrar uma linha certa para consertar outra, e o diagnostico deixa
    de ser gratuito. O teste le o gabarito de verdade: e a premissa que
    autoriza a conclusao, nao um detalhe de implementacao.
    """
    from extrair import RX_SUMULA
    from gabarito import NOMES_DO_GABARITO, carregar
    from particao import documentos_da_parte

    # O arquivo mudou de nome na versao final do dataset (goldenset.csv ->
    # goldenset_offsets.csv); conferir so o nome antigo fazia este teste PULAR
    # em silencio, que e pior do que falhar.
    if not any((AQUI / nome).exists() for nome in NOMES_DO_GABARITO):
        pytest.skip("goldenset nao esta neste checkout (insumo de terceiro, fora do git)")
    docs = documentos_da_parte("ajuste")
    cits = [c for c in carregar() if c.documento_id in docs]
    sumulas = [c for c in cits if RX_SUMULA.search(c.trecho)]
    assert sumulas, "nenhuma sumula na metade AJUSTE; o diagnostico nao teria o que medir"
    assert all(c.tipo == "jurisprudencia" for c in sumulas)
    assert not [c for c in cits if c.tipo == "lei" and RX_SUMULA.search(c.trecho)]


# ------------------------------------------------------------------ REGRA 0
def test_montar_recusa_a_parte_tudo():
    """'tudo' misturaria a metade lacrada na medicao de desenvolvimento."""
    import uniao
    with pytest.raises(ValueError, match="lacrada"):
        uniao.montar(parte="tudo")


def test_a_metade_lacrada_exige_bandeira_explicita(capsys, monkeypatch):
    import uniao
    monkeypatch.setattr(sys, "argv", ["uniao", "--parte", "lacrado"])
    assert uniao.main() == 2
    assert "uma vez" in capsys.readouterr().out
