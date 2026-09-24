"""Número em dois registros, classe da citação aponta um só -> `desempatado`."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from caminhos import banco  # noqa: E402
from classificar import classificar  # noqa: E402
from extrair import Span  # noqa: E402
from indice_cabecalho import IndiceCanonico  # noqa: E402
from pipeline import confianca_final  # noqa: E402

# Na base: AgInt no RECURSO ESPECIAL Nº 1.597.443 (2684973273) e
# AgInt nos EMBARGOS DE DIVERGÊNCIA EM RESP Nº 1597443 (2679428592).
RESP, EDIV = 2684973273, 2679428592


class Desempate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = IndiceCanonico(banco()).construir()

    def dec(self, cit):
        return classificar(Span(0, len(cit), cit, "identificada"), self.idx, cit)

    def test_classe_escrita_desempata_com_confianca_cheia(self):
        d = self.dec("AgInt no Recurso Especial nº 1.597.443 - PR")
        self.assertEqual((d.classificacao, d.id_canonico, d.rota), ("real", RESP, "numero:desempatado"))
        self.assertEqual(confianca_final(d), 1.0)

    def test_outra_classe_desempata_para_o_outro_registro(self):
        d = self.dec("AgInt nos Embargos de Divergência em REsp nº 1.597.443 - PR")
        self.assertEqual((d.id_canonico, d.rota), (EDIV, "numero:desempatado"))

    def test_so_o_numero_continua_ambiguo(self):
        d = self.dec("nº 1.597.443 - PR")
        self.assertEqual((d.classificacao, d.rota), ("real", "numero:ambiguo"))
        self.assertEqual(confianca_final(d), 0.65)


if __name__ == "__main__":
    unittest.main()
