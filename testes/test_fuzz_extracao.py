"""Robustez do extrator por PROPRIEDADE, não por decoreba dos 195.

O pipeline congelado marca 1,083 nos 195 trechos do goldenset. Esses 195 são
DEV: continuar ajustando regex contra os erros deles não mede robustez, mede
memorização — e o ganho não transfere para o TEST, que é o único lugar onde o
número conta.

Estes testes fazem o contrário. Constroem citações a partir de **modelos**,
aplicam perturbações que existem em documento real (OCR, espaço não-separável,
quebra de linha, variação tipográfica, separador de milhar) e cobram
invariantes que valem para qualquer entrada:

``offsets``     `texto[s.inicio:s.fim] == s.trecho`, sempre. O validador do
                desafio confere isso e reprova a submissão inteira quando
                falha — foi por um espaço não-separável que quase aconteceu.
``sem sobreposição``  a métrica recusa predições sobrepostas entre si.
``dígitos``     o número extraído tem os dígitos do número escrito. É aqui
                que mora o bug do separador de milhar, que já apareceu TRÊS
                vezes: `Tema 1.190` virava `Tema 1` porque a regex casava
                `\\d{1,4}` e parava no ponto.
``não quebra``  entrada adversarial não levanta exceção.

Nenhum caso aqui foi copiado do goldenset. Se um destes testes falhar, o
conserto vai para `bracis-next`, nunca para o pipeline congelado.
"""

import random
import re
import sys
import unicodedata
from pathlib import Path

import pytest

SOLUCAO = Path(__file__).resolve().parents[1] / "solucao"
if str(SOLUCAO) not in sys.path:
    sys.path.insert(0, str(SOLUCAO))

from extrair import extrair  # noqa: E402

SEMENTE = 20260908

#: Modelos de citação. Escritos aqui, não colhidos do goldenset.
CLASSES = ("REsp", "AREsp", "RE", "AI", "HC", "RHC", "MS", "ADI", "ADPF",
           "RCL", "AgRg", "EDcl", "ApCiv", "RMS", "CC")
UFS = ("SP", "RJ", "MG", "DF", "BA", "RS", "PR", "PE", "CE", "GO")


def _digitos(t: str) -> str:
    return re.sub(r"\D", "", t)


def _com_milhar(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def citacoes(rnd: random.Random, quantas: int = 60):
    """Gera (texto, dígitos esperados) para citações plausíveis e variadas."""
    fora = []
    for _ in range(quantas):
        classe = rnd.choice(CLASSES)
        n = rnd.choice([
            rnd.randint(1, 999),            # curtos: RCL 3152
            rnd.randint(1_000, 99_999),
            rnd.randint(100_000, 9_999_999),  # REsp 1.846.123
        ])
        numero = _com_milhar(n) if rnd.random() < 0.6 else str(n)
        marca = rnd.choice(["n. ", "nº ", "n° ", "N. ", "", "nº", "no. "])
        uf = f"/{rnd.choice(UFS)}" if rnd.random() < 0.5 else ""
        fora.append((f"{classe} {marca}{numero}{uf}", str(n)))
    return fora


def _envolver(rnd: random.Random, cit: str) -> str:
    """Põe a citação em prosa, porque o extrator olha o contexto anterior."""
    antes = rnd.choice([
        "Conforme decidido no ", "Nos termos do ", "Vide ",
        "A Corte, ao julgar o ", "Precedente: ", "Como assentado no ",
    ])
    depois = rnd.choice([
        ", de relatoria do Ministro.", " e outros do mesmo teor.",
        ".", ", julgado em sessao virtual.",
    ])
    return antes + cit + depois


# --------------------------------------------------------------------------
# Perturbações. Cada uma é 1:1 em caracteres OU documentada como não sendo.
# --------------------------------------------------------------------------

ESPACOS = (" ", " ", " ", " ", "﻿")
TRACOS = ("‐", "‑", "‒", "–", "—", "−")
#: Confusões clássicas de OCR. Não se espera que o extrator as corrija; o que
#: se cobra é que ele não quebre nem invente offset inválido.
OCR = {"0": "O", "1": "l", "5": "S", "8": "B", "6": "G", "2": "Z"}


def trocar_espacos(rnd, t):
    return "".join(rnd.choice(ESPACOS) if c == " " and rnd.random() < 0.3 else c
                   for c in t)


def trocar_tracos(rnd, t):
    return "".join(rnd.choice(TRACOS) if c == "-" else c for c in t)


def quebrar_linha(rnd, t):
    i = rnd.randrange(1, max(2, len(t)))
    return t[:i] + "\n" + t[i:]


def ruido_ocr(rnd, t):
    return "".join(OCR.get(c, c) if c.isdigit() and rnd.random() < 0.15 else c
                   for c in t)


def caixa_alta(rnd, t):
    return t.upper()


def acento_decomposto(rnd, t):
    return unicodedata.normalize("NFD", t)


PERTURBACOES = (trocar_espacos, trocar_tracos, quebrar_linha, ruido_ocr,
                caixa_alta, acento_decomposto)


# --------------------------------------------------------------------------
# Invariantes universais: valem para QUALQUER texto.
# --------------------------------------------------------------------------


def conferir_invariantes(texto: str) -> list:
    spans = extrair(texto)
    for s in spans:
        assert texto[s.inicio:s.fim] == s.trecho, (
            f"offset invalido: texto[{s.inicio}:{s.fim}]="
            f"{texto[s.inicio:s.fim]!r} != trecho={s.trecho!r}. O validador "
            f"do desafio confere isso e reprova a submissao inteira."
        )
        assert s.inicio < s.fim
    for a, b in zip(spans, spans[1:]):
        assert a.fim <= b.inicio, "spans sobrepostos: a metrica recusa"
    return spans


class TestInvariantesSobPerturbacao:
    @pytest.mark.parametrize("nome", [p.__name__ for p in PERTURBACOES])
    def test_offsets_e_sobreposicao(self, nome):
        rnd = random.Random(SEMENTE)
        perturbar = next(p for p in PERTURBACOES if p.__name__ == nome)
        for cit, _ in citacoes(rnd, 60):
            texto = perturbar(rnd, _envolver(rnd, cit))
            conferir_invariantes(texto)

    def test_perturbacoes_combinadas(self):
        rnd = random.Random(SEMENTE + 1)
        for cit, _ in citacoes(rnd, 80):
            texto = _envolver(rnd, cit)
            for p in rnd.sample(PERTURBACOES, rnd.randint(1, 3)):
                texto = p(rnd, texto)
            conferir_invariantes(texto)


class TestSeparadorDeMilhar:
    """O bug que ja apareceu tres vezes neste projeto."""

    @pytest.mark.parametrize("n", [1190, 1234, 12345, 123456, 1846123, 9999999])
    def test_ponto_nao_trunca_o_numero(self, n):
        texto = f"Conforme o REsp n. {_com_milhar(n)}/SP, a Corte decidiu."
        spans = conferir_invariantes(texto)
        assert spans, f"nao extraiu nada de {_com_milhar(n)}"
        juntos = "".join(_digitos(s.trecho) for s in spans)
        assert str(n) in juntos, (
            f"{_com_milhar(n)} deveria produzir os digitos {n}; saiu {juntos!r}. "
            f"Foi assim que `Tema 1.190` virou `Tema 1`."
        )

    @pytest.mark.parametrize("marca", ["Tema", "Temas", "art.", "artigo"])
    def test_marca_normativa_com_milhar(self, marca):
        """Tema e artigo passam de 999 na vida real; sumula nao.

        `Tema 1.190` existe — a repercussao geral ja passou de mil — e
        `art. 1.234` existe em qualquer codigo. Foi por isso que `RX_TEMA`
        deixou de ser `\\d{1,4}`.
        """
        texto = f"Aplica-se o {marca} 1.190 ao caso."
        spans = conferir_invariantes(texto)
        juntos = "".join(_digitos(s.trecho) for s in spans)
        assert "1190" in juntos, (
            f"{marca} 1.190 truncado para {juntos!r}. Foi assim que "
            f"`Tema 1.190` virou `Tema 1` em 52 de 2.239 spans."
        )

    def test_sumula_com_separador_e_caso_que_nao_existe(self):
        """Documenta uma decisao, nao um bug.

        `RX_SUMULA` ainda usa `\\d{1,4}` sem grupo de milhar — a MESMA forma
        do bug que ja apareceu tres vezes. Aqui nao e defeito: a maior sumula
        em circulacao esta na casa das centenas (STF ~736, STJ ~670, TST
        ~460, Vinculante <= 60), entao `Sumula 1.190` nao existe e consertar
        a regex seria ajustar o pipeline congelado a um caso inventado pelo
        proprio teste.

        Se um dia aparecer sumula de quatro digitos com separador, este teste
        e o registro de que a decisao foi tomada de olhos abertos.
        """
        spans = conferir_invariantes("Aplica-se a Sumula 211 do STJ ao caso.")
        assert "211" in "".join(_digitos(s.trecho) for s in spans)

    def test_com_e_sem_ponto_dao_os_mesmos_digitos(self):
        a = conferir_invariantes("Vide o REsp 1.846.123/SP no caso.")
        b = conferir_invariantes("Vide o REsp 1846123/SP no caso.")
        da = "".join(_digitos(s.trecho) for s in a)
        db = "".join(_digitos(s.trecho) for s in b)
        assert da == db, f"pontuado {da!r} != cru {db!r}"


class TestEspacoNaoSeparavel:
    @pytest.mark.parametrize("esp", ESPACOS)
    def test_mesmos_digitos_que_com_espaco_normal(self, esp):
        normal = "Conforme o REsp n. 3.647.129-RS, nego provimento."
        estranho = normal.replace(" ", esp)
        da = "".join(_digitos(s.trecho) for s in conferir_invariantes(normal))
        db = "".join(_digitos(s.trecho) for s in conferir_invariantes(estranho))
        assert da == db, (
            f"espaco {esp!r} mudou a extracao: {da!r} -> {db!r}. A troca de "
            f"espacos e 1:1 em caracteres, entao o resultado tem de ser igual."
        )


class TestCNJ:
    #: O CNJ solto so conta como citacao DEPOIS da zona de cabecalho: antes
    #: dela ele e o numero dos proprios autos. Ver `ZONA_CABECALHO` em
    #: `extrair.py`.
    CORPO = "Trata-se de recurso interposto contra decisao. " * 20

    def test_pontuado_e_cru_dao_os_mesmos_digitos(self):
        # O contexto importa duas vezes: `Autos ...` e `Processo ...` marcam o
        # numero do PROPRIO documento, e a posicao no texto tambem — antes da
        # zona de cabecalho, o CNJ solto e dos autos.
        a = conferir_invariantes(self.CORPO + "Precedente: 0003152-05.2005.4.03.6100, do TRF3.")
        b = conferir_invariantes(self.CORPO + "Precedente: 00031520520054036100, do TRF3.")
        da = "".join(_digitos(s.trecho) for s in a)
        db = "".join(_digitos(s.trecho) for s in b)
        assert "00031520520054036100" in da, f"CNJ pontuado saiu como {da!r}"
        assert "00031520520054036100" in db, f"CNJ cru saiu como {db!r}"

    def test_o_numero_dos_autos_continua_sendo_distrator(self):
        # Nao e falha de extracao: o formato e identico ao de uma citacao e o
        # que distingue e o rotulo anterior. Perder isto faria o pipeline
        # mascarar o proprio processo.
        for prefixo in ("Autos", "Processo", "Nos autos do processo"):
            spans = conferir_invariantes(
                f"{prefixo} 0003152-05.2005.4.03.6100 em apenso.")
            assert not spans, f"{prefixo!r} deveria marcar distrator"

    def test_cnj_nao_vira_dois_spans(self):
        spans = conferir_invariantes(
            self.CORPO + "Precedente: 0003152-05.2005.4.03.6100.")
        assert len(spans) <= 1, f"CNJ partido em {len(spans)} spans"

    def test_cnj_dentro_da_zona_de_cabecalho_nao_e_citacao(self):
        """Regra deliberada, e a que protege o proprio processo.

        Nos primeiros 700 caracteres o CNJ solto e o numero dos autos. Marcar
        aquilo como citacao externa faria o pipeline mascarar a identidade do
        documento em vez do precedente.
        """
        assert conferir_invariantes("0003152-05.2005.4.03.6100 - APELACAO CIVEL") == []


class TestNaoQuebra:
    @pytest.mark.parametrize("texto", [
        "", " ", "\n\n\n", "REsp", "n.", "1", "." * 500,
        "9" * 5000,
        "REsp " + "1" * 200,
        "  REsp 1.234 ​",
        "ADI   nº 5.529",
        "REsp 1.234.567/SP REsp 1.234.567/SP REsp 1.234.567/SP",
    ])
    def test_entrada_adversarial(self, texto):
        conferir_invariantes(texto)

    def test_texto_aleatorio_nao_levanta(self):
        rnd = random.Random(SEMENTE + 2)
        alfabeto = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:-/nºªREspHCADI\n "
        for _ in range(200):
            texto = "".join(rnd.choice(alfabeto)
                            for _ in range(rnd.randint(0, 400)))
            conferir_invariantes(texto)


class TestEnumeracaoNaoSeFunde:
    """Tres citacoes seguidas sao tres spans, nunca um.

    Fundir enumeracao foi o erro que ja apareceu no conversor da ontologia v1;
    aqui ele custaria dois falsos negativos e um falso positivo de uma vez.
    """

    def test_tres_seguidas(self):
        texto = ("Precedentes: REsp 1.111.111/SP, REsp 2.222.222/RJ e "
                 "REsp 3.333.333/MG.")
        spans = conferir_invariantes(texto)
        juntos = [_digitos(s.trecho) for s in spans]
        assert len([j for j in juntos if len(j) >= 7]) >= 3, (
            f"tres citacoes viraram {len(spans)} spans: {juntos}"
        )
