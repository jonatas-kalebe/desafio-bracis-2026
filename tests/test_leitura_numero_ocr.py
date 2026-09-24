"""Leitura do número sob OCR pesado (frases sintéticas + registros da base)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from caminhos import banco  # noqa: E402
from classificar import classificar  # noqa: E402
from extrair import Span  # noqa: E402
from indice_cabecalho import (IndiceCanonico, chaves_agressivas, chaves_de_numero,  # noqa: E402
                              leituras_de_borda, sem_uf_final)


class Leitura(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = IndiceCanonico(banco()).construir()

    def dec(self, cit, texto=None):
        texto = texto or cit
        a = texto.index(cit)
        return classificar(Span(a, a + len(cit), cit, "identificada"), self.idx, texto)

    def test_ordinal_nao_e_letra_de_palavra(self):
        # `nºS61` = nº 561; o `º` não gruda o `S` numa palavra
        self.assertIn("5617320126240051", {k[-16:] for k in chaves_de_numero("REspe nºS61-73.2012.6.24.0051/SC")})

    def test_letra_colada_em_palavra_nao_vira_digito(self):
        # o `l` de `aPl` (APL) não é dígito
        self.assertTrue(all(not k.startswith("17") for k in chaves_de_numero("aPl70O015S-22.Z022.7.0O.000O")))

    def test_uf_partida_nao_vira_digito(self):
        self.assertEqual(sem_uf_final("MS n* Zb700|D F"), "MS n* Zb700")
        self.assertEqual(chaves_agressivas("MS n* Zb700|D F"), {"26700"})

    def test_hipoteses_de_borda(self):
        self.assertIn("68229", leituras_de_borda("ReclaMAÇÃob8.2Z9"))
        self.assertIn("41383", leituras_de_borda("Rc l41 .383"))

    def test_borda_nao_inventa_real(self):
        # número ausente da base continua sem alvo, mesmo com letras na borda
        d = self.dec("Rcl l9.876.543.21O/SP")
        self.assertNotEqual(d.classificacao, "real")

    def test_parentese_antes_do_tribunal_colado(self):
        # `…0000) do Supremo Tribunal Federal`: o tribunal é da citação
        num = next(k for k, v in self.idx.por_numero.items()
                   if len(k) >= 6 and v and {r.tribunal for r in v} == {"TSE"})
        cit = f"REspe nº {num}"
        texto = f"Conforme o {cit}) do Supremo Tribunal Federal, nego."
        self.assertNotEqual(self.dec(cit, texto).classificacao, "real")


if __name__ == "__main__":
    unittest.main()
