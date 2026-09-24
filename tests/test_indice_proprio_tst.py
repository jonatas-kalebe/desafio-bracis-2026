"""Regressoes do indice de autos proprios, sem usar o gabarito BRACIS."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

SOLUCAO = Path(__file__).resolve().parents[1] / "solucao"
sys.path.insert(0, str(SOLUCAO))

from indice_cabecalho import IndiceCanonico, numero_proprio_tst  # noqa: E402


class NumeroProprioTST(unittest.TestCase):
    def test_ementa_longa_e_precedente_nao_substituem_os_autos(self):
        anterior = "Precedente: TST-RR-11111-11.2011.5.01.0001. "
        proprio = "TST-AIRR-22222-22.2022.5.02.0002"
        posterior = " Citou TST-RR-33333-33.2023.5.03.0003."
        texto = anterior + ("Ementa longa. " * 220) + (
            "Vistos, relatados e discutidos estes autos de Agravo de Instrumento "
            f"em Recurso de Revista n° {proprio}, em que são partes..."
        ) + posterior
        self.assertGreater(texto.index("Vistos"), 2400)
        self.assertEqual(numero_proprio_tst(texto), "00222222220225020002")

    def test_mencao_no_corpo_sem_formula_nao_e_autos_proprios(self):
        self.assertIsNone(numero_proprio_tst(
            "Segundo o precedente TST-AIRR-22222-22.2022.5.02.0002, decide-se."))

    def test_base_canonica_tem_proprios_sem_expandir_corpo_inteiro(self):
        from caminhos import banco as caminho_banco
        banco = caminho_banco()
        if not banco.exists():
            self.skipTest("banco canonico ausente")
        indice = IndiceCanonico(banco).construir()
        tst = [r for r in indice.registros.values()
               if r.tribunal == "TST" and r.natureza == "acordao"]
        # v1: 200 acórdãos TST; v2 removeu dois (TST 2016, 7ª Turma).
        self.assertIn(len(tst), (198, 200))
        self.assertGreaterEqual(sum(r.numero_proprio is not None for r in tst), 190)
        for r in tst:
            if r.numero_proprio:
                self.assertIn(r, indice.candidatos(r.numero_proprio, tribunal="TST"))


if __name__ == "__main__":
    unittest.main()
