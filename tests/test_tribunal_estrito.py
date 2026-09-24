"""Tribunal escrito na citação contradiz o registro -> não há candidato (τ)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from caminhos import banco  # noqa: E402
from classificar import classificar  # noqa: E402
from extrair import Span  # noqa: E402
from indice_cabecalho import IndiceCanonico  # noqa: E402


class TribunalEstrito(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = IndiceCanonico(banco()).construir()
        # um número que só existe em registros do STJ
        for num, regs in cls.idx.por_numero.items():
            if len(num) >= 6 and regs and {r.tribunal for r in regs} == {"STJ"}:
                cls.num = num
                break

    def test_filtro_brando_e_estrito(self):
        self.assertTrue(self.idx.candidatos(self.num, tribunal="STF"))            # contexto: brando
        self.assertEqual(self.idx.candidatos(self.num, tribunal="STF", tribunal_estrito=True), [])

    def test_tribunal_colado_depois_do_span_tambem_e_da_citacao(self):
        # convenção oficial: `do STF` fica FORA do span, mas pertence à citação
        texto = f"Conforme o HC {self.num} do STF, nego provimento."
        a = texto.index("HC")
        b = a + len(f"HC {self.num}")
        d = classificar(Span(a, b, texto[a:b], "identificada"), self.idx, texto)
        self.assertNotEqual(d.classificacao, "real")

    def test_citacao_que_nomeia_outro_tribunal_nao_vira_real(self):
        cit = f"HC {self.num} do STF"
        d = classificar(Span(0, len(cit), cit, "identificada"), self.idx, cit)
        self.assertNotEqual(d.classificacao, "real")
        cit_ok = f"HC {self.num} do STJ"
        d = classificar(Span(0, len(cit_ok), cit_ok, "identificada"), self.idx, cit_ok)
        self.assertEqual(d.classificacao, "real")


if __name__ == "__main__":
    unittest.main()
