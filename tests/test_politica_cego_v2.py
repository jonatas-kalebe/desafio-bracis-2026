"""Regressões dos mecanismos corrigidos a partir da avaliação cega v2 (forma livre).

Frases SINTÉTICAS; nenhuma vem do cego_v2 nem do gabarito oficial.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

import normativos  # noqa: E402
from extrair import extrair  # noqa: E402
from indice_cabecalho import chave_cnj  # noqa: E402


def trechos(texto: str) -> list[str]:
    return [s.trecho for s in extrair(texto)]


class TribunalPorExtenso(unittest.TestCase):
    def test_generica_com_tribunal_por_extenso(self):
        for cit in ("precedente do Superior Tribunal Militar de 2019, da relatoria de Ana Lima",
                    "julgado do Tribunal Superior\ndo Trabalho de 2017, sob a relatoria de João Reis",
                    "julgamento do Supremo Tribunal Federal de 2022, de relatoria de Rosa Prado",
                    "precedente\nde 2021 do Tribunal Superior Eleitoral da relatoria de Paulo Neves",
                    "julgado do Superior Trlbunal Militar de 2023, da relatoria de Jose Coelho"):
            with self.subTest(cit=cit):
                spans = extrair(f"Invoca-se o {cit}, que resolve a questão.")
                self.assertEqual([(s.trecho, s.familia) for s in spans], [(cit, "generica")])

    def test_sumula_com_tribunal_por_extenso(self):
        for cit, esperado in (("Súmula 443 do Superior Tribunal de Justiça", [1289711022]),
                              ("Súmula 331 do Tribunal Superior\ndo Trabalho", [1431369957])):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Aplica-se a {cit}, por fim."))
                self.assertEqual(normativos.resolver(cit), (esperado, "sumula"))

    def test_tribunal_citado_por_extenso(self):
        self.assertEqual(normativos.tribunal_citado("do Superior Tribunal de Justiça"), "STJ")
        self.assertEqual(normativos.tribunal_citado("do Tribunal Superior Eleitoral"), "TSE")
        self.assertIsNone(normativos.tribunal_citado("do Tribunal de Justiça de São Paulo"))


class NumerosEClasses(unittest.TestCase):
    def test_artigo_de_quatro_digitos_sem_ponto(self):
        self.assertIn("artigo 1323 do Código de Processo Civil",
                      trechos("Nos termos do artigo 1323 do Código de Processo Civil, decide-se."))

    def test_classes_de_stf_stm_tse(self):
        for cit in ("Segundo Agravo Regimental no Recurso Extraordinário com Agravo nº 1456034/SP",
                    "Habeas Corpus Criminal 7000020-68.2026.7.00.0000/MG",
                    "Embargos de Declaração\nna Prestação de Contas nº 977-37.2010.6.00.0000"):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Conforme o {cit}, decide-se."))

    def test_inscricao_na_oab_com_uf_nao_e_citacao(self):
        self.assertEqual(trechos("Advogado OAB/RO nº 19.847"), [])
        self.assertEqual(trechos("Defensor Dativo OAB/MS nº 18.226"), [])

    def test_cnj_com_espaco_dentro_do_campo(self):
        self.assertEqual(chave_cnj("Nº 1-19. 201 7.6.18.0021"), chave_cnj("1-19.2017.6.18.0021"))


if __name__ == "__main__":
    unittest.main()
