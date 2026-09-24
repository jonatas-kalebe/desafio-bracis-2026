"""Chaves do número no índice sob OCR que põe dígitos nas palavras da classe."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from indice_cabecalho import chaves_de_numero  # noqa: E402


class Chaves(unittest.TestCase):
    def test_zero_de_ocr_na_classe_nao_gruda_no_numero(self):
        # `n0s`/`n0` = `nos`/`no` lidos pelo OCR; `b` é o 6: o número é 1.234.606.
        self.assertIn("1234606", chaves_de_numero("AgInt n0s EDcl n0 AREsp 1234b06/SP"))

    def test_numero_com_espaco_e_ponto_continua_inteiro(self):
        self.assertIn("1741784", chaves_de_numero("REsp 1.741. 784/SP"))


if __name__ == "__main__":
    unittest.main()
