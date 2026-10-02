"""Uma genérica não engole uma citação numerada (frases sintéticas).

`precedente do STJ (REsp 1741784/PR, Rel. Min. X)` virava UMA `incompleta` que
ia da âncora até o relator, e a citação `real` sumia. As genéricas legítimas
(sem número de processo, só ano) continuam inteiras.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "solucao"))

from extrair import extrair, tem_numero_de_processo  # noqa: E402
from neural.bracos import sem_genericas_sobre_numeradas  # noqa: E402


def _spans(texto):
    return [(texto[s.inicio:s.fim], s.familia) for s in extrair(texto)]


class NumeroDeProcesso(unittest.TestCase):
    def test_numero_x_ano(self):
        sim = ["REsp 1741784/PR", "Rcl 58.500", "RO 1.662/GO", "HC 223.456", "AR 2785",
               "RR-517-84.2013.5.09.0127", "REsp l.74l.784/PR"]
        nao = ["Rcl de 2021, Rel. Min. Rosa Weber", "julgado do STF proferido em 2024",
               "Reclamação do STF, de 2025, Rel. Min. X", "precedente do STM de 2023", ""]
        for t in sim:
            with self.subTest(t=t):
                self.assertTrue(tem_numero_de_processo(t))
        for t in nao:
            with self.subTest(t=t):
                self.assertFalse(tem_numero_de_processo(t))


class AchadosDaRevisao(unittest.TestCase):
    """Casos que a revisão adversarial de 01/10 reproduziu na primeira versão."""

    def test_ano_sob_ocr_nao_e_numero(self):
        for t in ["RR 202S", "RR de 202S, Rel. Min. X", "StM, 201G", "AgRg no REsp de 201O",
                  "ST­F, 2­023", "STM, 2\n 021", "2​021"]:
            with self.subTest(t=t):
                self.assertFalse(tem_numero_de_processo(t))

    def test_cep_nao_e_numero(self):
        self.assertFalse(tem_numero_de_processo("AC 69900-000"))

    def test_generica_com_ano_ocr_fica(self):
        texto = "Segundo precedente do TST (RR 202S, Rel. Min. Jose Roberto Freire Pimenta), devido."
        self.assertTrue(any(f == "generica" for _, f in _spans(texto)), _spans(texto))

    def test_tema_nao_derruba_generica(self):
        from extrair import numerada_que_vence_generica
        self.assertFalse(numerada_que_vence_generica("Tema 104"))
        self.assertFalse(numerada_que_vence_generica("Temã 2.680"))
        self.assertTrue(numerada_que_vence_generica("REsp 1741784/PR"))

    def test_gener_na_mesma_borda_fica_como_apoio(self):
        texto = "precedente do STJ (REsp 1741784/PR, Rel. Min. Joel Ilan Paciornik)"
        i, f = texto.index("REsp"), texto.index("/PR") + 3
        todos = [{"inicio": i, "fim": f, "familia": "IDENT", "origem": "regra"},
                 {"inicio": i, "fim": f, "familia": "GENER", "origem": "B"},
                 {"inicio": 0, "fim": len(texto), "familia": "GENER", "origem": "A"}]
        self.assertEqual(sem_genericas_sobre_numeradas(texto, todos), todos[:2])


class Regras(unittest.TestCase):
    def test_numerada_dentro_da_generica_sobrevive(self):
        casos = {
            "Segundo precedente do STJ (REsp 1741784/PR, Rel. Min. Joel Ilan Paciornik), o recurso é cabível.":
                "REsp 1741784/PR",
            "Conforme precedente do STJ (REsp 1522200/SC – Rel. Min. Humberto Martins – julgado em 2015), incide.":
                "REsp 1522200/SC",
        }
        for texto, numerada in casos.items():
            with self.subTest(texto=texto):
                spans = _spans(texto)
                self.assertIn((numerada, "identificada"), spans)
                self.assertFalse(any(f == "generica" for _, f in spans), spans)

    def test_genericas_legitimas_intactas(self):
        casos = [
            "Invoca-se o julgado do STF proferido em 2024 pela relatoria de Dias Toffoli, no ponto.",
            "Ver acórdão do STJ julgado em 2023 sob relatoria de Assusete Magalhães.",
            "Cita-se a Rcl de 2021, Rel. Min. Rosa Weber, no mesmo sentido.",
            "Há precedente do STF de 2024, da relatoria de Cármen Lúcia, sobre o tema.",
        ]
        for texto in casos:
            with self.subTest(texto=texto):
                self.assertTrue(any(f == "generica" for _, f in _spans(texto)), _spans(texto))


class Hibrido(unittest.TestCase):
    def test_gener_que_contem_numerada_da_regra_sai(self):
        texto = "precedente do STJ (REsp 1741784/PR, Rel. Min. Joel Ilan Paciornik)"
        i = texto.index("REsp")
        f = texto.index("/PR") + 3
        todos = [{"inicio": i, "fim": f, "familia": "IDENT", "origem": "regra"},
                 {"inicio": 0, "fim": len(texto), "familia": "GENER", "origem": "B"},
                 {"inicio": 0, "fim": len(texto), "familia": "GENER", "origem": "A"}]
        saida = sem_genericas_sobre_numeradas(texto, todos)
        self.assertEqual(saida, [todos[0]])

    def test_gener_sem_numerada_fica(self):
        texto = "julgado do STF proferido em 2024 pela relatoria de Dias Toffoli"
        todos = [{"inicio": 0, "fim": len(texto), "familia": "GENER", "origem": "regra"},
                 {"inicio": 0, "fim": len(texto), "familia": "GENER", "origem": "B"}]
        self.assertEqual(sem_genericas_sobre_numeradas(texto, todos), todos)

    def test_numerada_so_neural_nao_derruba(self):
        """Só a numerada da REGRA derruba a genérica: um IDENT neural pode ser
        um pedaço espúrio dentro de uma genérica legítima."""
        texto = "Rcl de 2021, Rel. Min. Rosa Weber"
        todos = [{"inicio": 0, "fim": len(texto), "familia": "GENER", "origem": "regra"},
                 {"inicio": 0, "fim": 11, "familia": "IDENT", "origem": "B"}]
        self.assertEqual(sem_genericas_sobre_numeradas(texto, todos), todos)


if __name__ == "__main__":
    unittest.main()
