"""Regressões dos mecanismos corrigidos a partir da avaliação cega v1 (23/09/2026).

Frases SINTÉTICAS: nenhuma vem do cego_v1 nem do gabarito oficial. Cada bloco
testa um mecanismo, com o caso que tem de funcionar e o que não pode voltar.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

import normativos  # noqa: E402
from extrair import Span, extrair  # noqa: E402
from indice_cabecalho import chaves_de_numero, numero_proprio_tst  # noqa: E402
from pipeline import decidir  # noqa: E402

ART_290_CPM = 10590194
ART_373_CPC = 28893055
ART_186_CC = 10718759


def trechos(texto: str) -> list[str]:
    return [s.trecho for s in extrair(texto)]


class NomeDaLeiNaoEngoleProsa(unittest.TestCase):
    def test_para_no_fim_do_nome_da_lei(self):
        casos = {
            "O art. 93 da CF estabelece critérios objetivos.": "art. 93 da CF",
            "O artigo 7º da CLT impõe o registro.": "artigo 7º da CLT",
            "Pelo art. 186 do Código Civil responde quem causa dano.": "art. 186 do Código Civil",
            "O art. 14 do Código de Defesa do Consumidor trata disso.":
                "art. 14 do Código de Defesa do Consumidor",
            "O art. 5º da Lei nº 9.504/1997 exige registro.": "art. 5º da Lei nº 9.504/1997",
            "Vide art. 1º da Lei Complementar nº 64/1990 quanto ao ponto.":
                "art. 1º da Lei Complementar nº 64/1990",
        }
        for texto, esperado in casos.items():
            with self.subTest(texto=texto):
                self.assertIn(esperado, trechos(texto))

    def test_pontuacao_e_quebra_continuam_funcionando(self):
        self.assertIn("art 312 do Código\nde Processo Penal",
                      trechos("Aplica-se o art 312 do Código\nde Processo Penal, no ponto."))
        self.assertIn("art. 5º, LV, da Constituição Federal",
                      trechos("Viola o art. 5º, LV, da Constituição Federal, embora alegado."))


class LeiComRuidoOuPeloNumero(unittest.TestCase):
    def _decide(self, trecho):
        texto = f"Conforme o {trecho}, decide-se."
        i = texto.index(trecho)
        return decidir(texto, Span(i, i + len(trecho), trecho, "normativa"), None)

    def test_numero_da_lei_identifica_o_codigo(self):
        for trecho, alvo in (("art. 373 da Lei nº 13.105/2015", ART_373_CPC),
                             ("art. 186 da Lei 10.406/2002", ART_186_CC)):
            with self.subTest(trecho=trecho):
                d = self._decide(trecho)
                self.assertEqual((d["classificacao"], d["id_canonico"]), ("real", alvo))

    def test_ocr_no_nome_da_lei(self):
        # LC 64 tem 28 artigos: art. 237 é inventado, mesmo com `Lel` no OCR.
        self.assertEqual(normativos.lei_citada("art. 237 da Lel Complementar nº 64/1990"), "LC64")
        self.assertEqual(self._decide("art. 237 da Lel Complementar nº 64/1990")["classificacao"],
                         "inventada")
        self.assertEqual(normativos.lei_citada("art. 5º da Constituição Fedcral"), "CF")

    def test_ocr_no_numero_do_artigo(self):
        d = self._decide("artigo 29O do Código Penal Militar")
        self.assertEqual((d["classificacao"], d["id_canonico"]), ("real", ART_290_CPM))

    def test_ordinal_o_nao_vira_zero(self):
        self.assertEqual(normativos.resolver_dispositivo("art. 5o da CF"), [10641516])


class ClassesProcessuais(unittest.TestCase):
    def test_classes_que_faltavam(self):
        for cit in ("AgRg no CC nº 164.482/PR", "AgInt nos EREsp 2.598.903/SE",
                    "Agravo Interno nos Embargos de Divergência em Recurso Especial 1.726.922/RS",
                    "Recurso em Sentido Estrito nº 7000592-58.2025.7.00.0000/DF",
                    "Embargos de Declaração Criminal nº 7000650-66.2022.7.00.0000",
                    "AgR-AC nº 3.334/MG", "AgR-RO 906-78.2010.6.02.0000", "QO na AP 7.660/ES"):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Conforme o {cit}, decide-se."))

    def test_ocr_no_nome_da_classe(self):
        for cit in ("Agravo Regimental no Recurso em Habcas Corpus 104.595/PR",
                    "Agravo Regimental na Reclamaçao nº 39.354/SP"):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Conforme o {cit}, decide-se."))

    def test_palavra_com_letras_de_ocr_nao_e_numero(self):
        self.assertEqual(trechos("Interpôs recurso de revista sob o rito sumaríssimo."), [])
        self.assertEqual(trechos("O habeas corpus sob exame foi impetrado."), [])

    def test_numero_nao_atravessa_linha_em_branco(self):
        spans = trechos("Precedente ED-RR-12345-67.2020.5.01.0001.\n\nIII. CONCLUSÃO")
        self.assertTrue(all("III" not in s for s in spans), spans)


class GenericaComRuido(unittest.TestCase):
    def test_ancora_com_ocr(self):
        for cit in ("julgado do STJ proferido em 2022 pela rclatoria de Maria Silva",
                    "precedcnte do TSE de 2010, da relatoria de JOÃO SOUZA",
                    "Apelação do STM, de 202l, Rel. Mln. PEDRO ALVES",
                    "AgRg no CC de 2019, Rel. Min. Ana Costa"):
            with self.subTest(cit=cit):
                spans = extrair(f"Como decidiu o {cit} em caso análogo.")
                self.assertEqual([s.trecho for s in spans], [cit])
                self.assertEqual(spans[0].familia, "generica")

    def test_nome_do_relator_nao_engole_a_citacao_seguinte(self):
        spans = trechos("o precedente do STF de 2024, da relatoria de Flávio\nDino e "
                        "Súmula nº 211 do STJ, por fim, amparam a tese")
        self.assertIn("precedente do STF de 2024, da relatoria de Flávio\nDino", spans)
        self.assertIn("Súmula nº 211 do STJ", spans)


class NumerosDeAutos(unittest.TestCase):
    def test_hifenizacao_de_fim_de_linha_no_cnj(self):
        self.assertEqual(chaves_de_numero("TST-RR-25581-22-\n.2015.5.24.0091"),
                         chaves_de_numero("TST-RR-25581-22.2015.5.24.0091"))

    def test_autos_tst_com_espaco_na_cadeia_de_classe(self):
        for cadeia in ("TST-ED- RR-84200-72.2009.5.05.0611", "TST-AgR-E- ED-ED-RR-1660-93.2011.5.18.0009"):
            with self.subTest(cadeia=cadeia):
                texto = (f"Vistos, relatados e discutidos estes autos de Recurso nº {cadeia} , "
                         "em que são partes...")
                self.assertIsNotNone(numero_proprio_tst(texto))


if __name__ == "__main__":
    unittest.main()
