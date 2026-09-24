"""Regressões da política v2 e dos 4 bugs da revisão de 23/09/2026.

TODAS as frases aqui são sintéticas: nenhum id de documento, nenhum trecho do
gabarito. Cada bloco testa um MECANISMO (o tipo de erro), com casos positivos
(o que deve continuar funcionando) e negativos (o que não pode voltar).
"""
from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

import normativos  # noqa: E402
from extrair import Span, extrair  # noqa: E402
from indice_cabecalho import IndiceCanonico, cabecalho_proprio  # noqa: E402
from pipeline import decidir, familia_de, prever_texto  # noqa: E402

ART_5_CF = 10641516
ART_312_CPP = 10652044


def trechos(texto: str) -> list[str]:
    return [s.trecho for s in extrair(texto)]


def decidir_trecho(texto: str, trecho: str, familia: str, indice=None) -> dict:
    i = texto.index(trecho)
    return decidir(texto, Span(i, i + len(trecho), trecho, familia), indice)


# --------------------------------------------------------------------------
# 1. Política da referência genérica (v2): só com âncora é citação.
# --------------------------------------------------------------------------
class PoliticaGenerica(unittest.TestCase):
    def test_mencao_em_bloco_sem_ancora_nao_e_citacao(self):
        for frase in (
            "Conforme reiterados precedentes do Superior Tribunal de Justiça, nega-se provimento.",
            "Há sucessivos julgados do Supremo Tribunal Federal no mesmo sentido.",
            "Segundo reiterados precedentes do STJ, a tese não prospera.",
            "Aplica-se o artigo correspondente do Código de Processo Civil.",
            "É o entendimento consolidado da jurisprudência desta Corte.",
        ):
            with self.subTest(frase=frase):
                self.assertEqual(trechos(frase), [])

    def test_relatoria_e_ancora_suficiente(self):
        texto = ("Como decidiu julgado do STJ proferido em 2021 sob a relatoria de "
                 "Nancy Andrighi, o prazo é decadencial.")
        spans = extrair(texto)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].familia, "generica")
        self.assertTrue(spans[0].trecho.endswith("Nancy Andrighi"))
        d = decidir(texto, spans[0], None)
        self.assertEqual((d["classificacao"], d["id_canonico"]), ("incompleta", None))

    def test_classe_de_ano_com_relator_e_ancora_suficiente(self):
        texto = "O REsp de 2019, Rel. Min. Luis Felipe Salomão, afastou a tese."
        spans = extrair(texto)
        self.assertEqual([s.familia for s in spans], ["generica"])
        self.assertIn("Salomão", spans[0].trecho)
        self.assertNotIn("afastou", spans[0].trecho)


# --------------------------------------------------------------------------
# 2. Bug da UF: letra de OCR vale como dígito, mas `/SP` é UF.
# --------------------------------------------------------------------------
class NumeroComUF(unittest.TestCase):
    def test_uf_nao_e_engolida_pelo_numero(self):
        for cit in ("REsp 1.234.567/SP", "HC 654.321/BA", "RMS 12.345/SC",
                    "AREsp 1.996.496/RJ", "REsp 1.111.222 - GO"):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Veja-se o {cit}, julgado em 2020."))

    def test_letra_de_ocr_dentro_do_numero_continua_valendo(self):
        for cit in ("RESP 21737l8", "REsp 1.528.4S5/MG", "HC 170076O"):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"No {cit}, a turma decidiu."))

    def test_numero_nao_termina_em_letra_seguida_de_letra(self):
        for s in trechos("Conforme o REsp 1.234.567/SP e o HC 654.321/BA."):
            self.assertFalse(s.endswith("/S") or s.endswith("/B"), s)


# --------------------------------------------------------------------------
# 3. Bug da família por substring ("lei" em Eleitoral, "art" em Martins).
# --------------------------------------------------------------------------
class FamiliaSemSubstring(unittest.TestCase):
    def test_substring_nao_torna_normativo(self):
        for trecho in ("Recurso Especial Eleitoral nº 12.345",
                       "AgRg no REsp 1.234.567/RS, Rel. Min. Martins",
                       "Agravo Regimental no Recurso Especial Eleitoral 60.123",
                       "RHC 98.765/DF, Rel. Min. Bartolomeu"):
            with self.subTest(trecho=trecho):
                self.assertEqual(familia_de("identificada", trecho), "identificada")

    def test_normativo_de_verdade_continua_normativo(self):
        for trecho in ("art. 5º da CF", "Súmula 83 do STJ", "Lei nº 9.504/1997"):
            with self.subTest(trecho=trecho):
                self.assertEqual(familia_de("identificada", trecho), "normativa")


# --------------------------------------------------------------------------
# 4. Artigo sem lei identificável NUNCA sai `real`.
# --------------------------------------------------------------------------
class ArtigoSemLei(unittest.TestCase):
    def test_artigo_de_lei_fora_da_base_nao_resolve_para_a_cf(self):
        texto = "Nos termos do art. 5º da Lei 9.504/1997, o registro é exigido."
        self.assertIn("art. 5º da Lei 9.504/1997", trechos(texto))
        self.assertEqual(normativos.resolver("art. 5º da Lei 9.504/1997"), ([], "nenhuma"))
        d = decidir_trecho(texto, "art. 5º da Lei 9.504/1997", "normativa")
        self.assertEqual(d["classificacao"], "inventada")

    def test_artigo_com_separador_de_milhar_nao_vira_artigo_1(self):
        d = decidir_trecho("Ver art. 1.134 da Lei 13.105/2015.",
                           "art. 1.134 da Lei 13.105/2015", "normativa")
        self.assertNotEqual(d["classificacao"], "real")

    def test_artigo_solto_ou_anaforico_e_incompleta(self):
        for trecho in ("art. 14", "art. 14 desta Lei", "art. 5º da referida lei",
                       "artigo 7º deste Código"):
            with self.subTest(trecho=trecho):
                texto = f"Aplica-se o {trecho} ao caso."
                self.assertEqual(normativos.resolver(trecho)[1], "dispositivo_sem_lei")
                d = decidir_trecho(texto, trecho, "normativa")
                self.assertEqual((d["classificacao"], d["id_canonico"]), ("incompleta", None))

    def test_artigo_de_lei_conhecida_continua_real(self):
        casos = {"art. 5º da CF": ART_5_CF,
                 "art. 5º, LV, da Constituição Federal": ART_5_CF,
                 "art. 312 do CPP": ART_312_CPP,
                 # nível 2: quebra de linha no meio do nome da lei
                 "art 312 do Código\nde Processo Penal": ART_312_CPP}
        for trecho, esperado in casos.items():
            with self.subTest(trecho=trecho):
                d = decidir_trecho(f"Invoca-se o {trecho}.", trecho, "normativa")
                self.assertEqual((d["classificacao"], d["id_canonico"]), ("real", esperado))

    def test_artigo_de_lei_conhecida_mas_fora_da_base_e_inventada(self):
        d = decidir_trecho("Ver art. 999 do CPC.", "art. 999 do CPC", "normativa")
        self.assertEqual(d["classificacao"], "inventada")


# --------------------------------------------------------------------------
# 5. Bug do cabeçalho: precedente citado na ementa não é número próprio.
# --------------------------------------------------------------------------
def _base_sintetica(registros: list[tuple]) -> Path:
    d = Path(tempfile.mkdtemp())
    caminho = d / "base.db"
    con = sqlite3.connect(caminho)
    con.execute("create table documentos (documento_id text, id integer, tribunal text, "
                "ano integer, relator text, natureza text, tipo text, texto text)")
    con.executemany("insert into documentos values (?,?,?,?,?,?,?,?)", registros)
    con.commit()
    con.close()
    return caminho


class CabecalhoProprio(unittest.TestCase):
    A = ("AgInt no RECURSO ESPECIAL Nº 1.111.111 - SP (2020/0000001-1)\n"
         "RELATOR : MINISTRO FULANO DE TAL\n"
         "EMENTA\nPROCESSUAL CIVIL. Precedente: REsp 2.222.222/RJ, Rel. Min. Beltrano.\n")
    B = ("RECURSO ESPECIAL Nº 2.222.222 - RJ (2019/0000002-2)\n"
         "RELATOR : MINISTRO BELTRANO\nEMENTA\nCIVIL. Tese qualquer.\n")

    def setUp(self):
        self.indice = IndiceCanonico(_base_sintetica([
            ("docA", 101, "STJ", 2021, "Fulano", "acordao", "AgInt", self.A),
            ("docB", 202, "STJ", 2020, "Beltrano", "acordao", "REsp", self.B),
        ])).construir()

    def test_cabecalho_proprio_para_no_corpo(self):
        cab = cabecalho_proprio(self.A)
        self.assertIn("1.111.111", cab)
        self.assertNotIn("2.222.222", cab)

    def test_sem_marcador_de_corpo_nao_corta(self):
        self.assertIsNone(cabecalho_proprio("RECURSO ESPECIAL Nº 3.333.333 - MG sem marcador"))

    def test_precedente_da_ementa_resolve_para_o_proprio_julgado(self):
        texto = "Conforme decidido no REsp 2.222.222/RJ, a tese não se aplica."
        preds = prever_texto(texto, self.indice)
        self.assertEqual([(p["classificacao"], p["id_canonico"]) for p in preds], [("real", 202)])

    def test_numero_so_da_ementa_nao_vira_real_do_registro_que_cita(self):
        # A cita B na ementa. Se B não existisse, a citação a 2.222.222 não
        # poderia resolver para A.
        indice = IndiceCanonico(_base_sintetica([
            ("docA", 101, "STJ", 2021, "Fulano", "acordao", "AgInt", self.A),
        ])).construir()
        preds = prever_texto("No REsp 2.222.222/RJ, decidiu-se.", indice)
        self.assertEqual([p["classificacao"] for p in preds], ["inventada"])


if __name__ == "__main__":
    unittest.main()
