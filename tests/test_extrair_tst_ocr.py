"""Casos de OCR TST independentes do gabarito BRACIS."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))
from extrair import extrair  # noqa: E402


class ExtracaoTSTOCR(unittest.TestCase):
    def test_confusao_ocr_dentro_do_cnj_preserva_citacao_completa(self):
        citacao = "TST-AIRR-1524-44.2O11.5.06.0005"
        texto = "Segundo " + citacao + ", o precedente orienta a decisão."
        self.assertIn(citacao, [s.trecho for s in extrair(texto)])

    def test_nao_engole_proxima_secao(self):
        citacao = "TST-ED-RR-12345-67.2020.5.01.0001"
        texto = "Precedente " + citacao + ".\n\nIII. CONCLUSÃO"
        self.assertIn(citacao, [s.trecho for s in extrair(texto)])
        self.assertFalse(any("III" in s.trecho for s in extrair(texto)))

    def test_quebra_no_prefixo_e_campo_ocr(self):
        citacao = "TST-\nAIRR-1524-44.2O11.5.06.0005"
        texto = "O acórdão " + citacao + " foi citado."
        self.assertIn(citacao, [s.trecho for s in extrair(texto)])


if __name__ == "__main__":
    unittest.main()
