"""Regressões dos mecanismos corrigidos a partir da avaliação cega v3 (misto).

Frases SINTÉTICAS; nenhuma vem do cego_v3 nem do gabarito oficial.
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


class Sumulas(unittest.TestCase):
    def test_ocr_no_numero_da_sumula(self):
        for cit, numero in (("Súmula 3O2 do TSE", 302), ("SÚMULA 8S7 do STF", 857),
                            ("Súmula 7g8 do STF", 798)):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Aplica-se a {cit}, por fim."))
                self.assertEqual(normativos.resolver(cit)[0], [])  # inventadas: nenhum id

    def test_ordinal_nao_e_ocr(self):
        self.assertEqual(normativos.resolver_sumula("Súmula 83 do STJ"), [1289710642])

    def test_forma_por_enunciado(self):
        for cit in ("número 83 da Súmula do STJ", "enunciado nº 83 da Súmula do STJ"):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Conforme o {cit}, nega-se."))
                self.assertEqual(normativos.resolver(cit), ([1289710642], "sumula"))


class ClassesEProtocolos(unittest.TestCase):
    def test_classes_novas(self):
        for cit in ("Ação Rescisória nº 6.992/RS", "AgInt na SLS nº 2.883/MA",
                    "Agravo Interno na Suspensão de Segurança nº 3.101/DF",
                    "Recurso de Revista com Agravo 1566-24.2015.5.06.0015",
                    "AREspe 0600355-57.2020.6.21.0045",
                    "Agravo Interno Criminal 7000331-22.2023.7.00.0000",
                    "Embargos de Declaração no Agravo Regimental no Agravo\nem Recurso Especial "
                    "Eleitoral 0601234-56.2020.6.05.0001"):
            with self.subTest(cit=cit):
                self.assertIn(cit, trechos(f"Conforme o {cit}, decide-se."))

    def test_sigla_grudada_em_protocolo_nao_e_citacao(self):
        for t in ("Protocolo nº 2025.MS.001177", "Protocolo nº 2025.RR.007733",
                  "SEI 2024-RCL-022310"):
            with self.subTest(t=t):
                self.assertEqual(trechos(t), [])

    def test_cnj_com_ponto_no_sequencial(self):
        self.assertEqual(chave_cnj("7.000.821-57.2021.7.00.0000"),
                         chave_cnj("7000821-57.2021.7.00.0000"))


class LeiEGenerica(unittest.TestCase):
    def test_conector_com_ocr_no_nome_da_lei(self):
        self.assertIn("artigo 370 do Código dc Defesa\ndo Consumidor",
                      trechos("Viola o artigo 370 do Código dc Defesa\ndo Consumidor, de plano."))

    def test_ancoras_genericas_forenses(self):
        for cit in ("orientação do STJ firmada em 2024 pela relatoria de Ana Lima",
                    "STJ, em precedente de 2025 da lavra de PEDRO ALVES",
                    "STJ, em decisão de 2021 relatada por Maria Souza"):
            with self.subTest(cit=cit):
                spans = extrair(f"Como assentou o {cit} em caso idêntico.")
                self.assertEqual([(s.trecho, s.familia) for s in spans], [(cit, "generica")])


if __name__ == "__main__":
    unittest.main()
