"""Valida a massa sintetica antes de usa-la para selecionar modelos."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

BRACIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BRACIS))
sys.path.insert(0, str(BRACIS / "solucao"))
from indice_cabecalho import IndiceCanonico, chaves_de_numero  # noqa: E402
from piloto_organico_tst import BASE, gerar  # noqa: E402


class MassaOrganica(unittest.TestCase):
    def test_rotulos_offsets_e_separacao_por_registro(self):
        indice = IndiceCanonico(BASE).construir()
        origens = {}
        with tempfile.TemporaryDirectory() as temp:
            raiz = Path(temp)
            manifesto = gerar(raiz)
            self.assertEqual(tuple(manifesto["variantes_por_parte"]["dev"]), (4, 5))
            for parte in ("treino", "dev", "auditoria"):
                itens = [json.loads(l) for l in (raiz / f"{parte}.jsonl").read_text(
                    encoding="utf-8").splitlines()]
                self.assertEqual(len(itens), manifesto["partes"][parte]["documentos"])
                for item in itens:
                    self.assertNotIn(item["origem"], {k for k, v in origens.items() if v != parte})
                    origens[item["origem"]] = parte
                    self.assertEqual(len(item["citacoes"]), 3)
                    for c in item["citacoes"]:
                        self.assertEqual(item["texto"][c["inicio"]:c["fim"]], c["trecho"])
                    real, inventada, incompleta = item["citacoes"]
                    self.assertEqual(real["classificacao"], "real")
                    self.assertEqual(inventada["classificacao"], "inventada")
                    self.assertEqual(incompleta["classificacao"], "incompleta")
                    for chave in chaves_de_numero(inventada["trecho"]):
                        self.assertNotIn(chave, indice.por_numero)
                    self.assertEqual(len(indice.por_numero_proprio[
                        next(iter(chaves_de_numero(real["trecho"]))) ]), 1)


if __name__ == "__main__":
    unittest.main()
