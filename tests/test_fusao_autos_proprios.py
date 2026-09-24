"""A existencia do processo nao torna os autos proprios uma citacao."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experimentos"))
try:  # braço neural EXPERIMENTAL: exige gliner_paranoico/laya instalados
    from bracis_pipeline_neural import fundir_propostas_ancoradas  # noqa: E402
except ImportError as e:  # pragma: no cover
    raise unittest.SkipTest(f"pipeline neural indisponível: {e}")


class FusaoAutosProprios(unittest.TestCase):
    def test_neural_sozinha_nao_adiciona_numero_de_autos_proprios(self):
        texto = "Processo nº 1835-06.2010.5.15.0042\nEmenta."
        s = texto.index("1835")
        propostas = [{"start": s, "end": s + len("1835-06.2010.5.15.0042") }]
        saida, stats = fundir_propostas_ancoradas(texto, [], propostas, None)
        self.assertEqual(saida, [])
        self.assertEqual(stats["neural_autos_proprios_descartado"], 1)

    def test_especialista_amplia_mesmo_cnj_com_relator(self):
        texto = "Citou TST-AIRR-12345-67.2020.5.01.0001, Rel. Min. Ana Silva."
        s = texto.index("TST-")
        curto = "TST-AIRR-12345-67.2020.5.01.0001"
        longo = "TST-AIRR-12345-67.2020.5.01.0001, Rel. Min. Ana Silva"
        regras = [(s, s + len(curto), "CASE", "regras", "identificada")]
        neural = [{"start": s, "end": s + len(longo), "cls": "CASE",
                   "origem": "neural_borda"}]
        saida, stats = fundir_propostas_ancoradas(texto, regras, neural, None)
        self.assertEqual(saida[0][:2], (s, s + len(longo)))
        self.assertEqual(stats["borda_ampliada_mesmo_numero"], 1)

    def test_especialista_amplia_numero_curto_com_relator(self):
        texto = "Citou REsp 607.930/DF, Rel. Min. Ana Silva."
        s = texto.index("REsp")
        curto = "REsp 607.930/DF"
        longo = "REsp 607.930/DF, Rel. Min. Ana Silva"
        saida, stats = fundir_propostas_ancoradas(
            texto, [(s, s + len(curto), "CASE", "regras", "identificada")],
            [{"start": s, "end": s + len(longo), "cls": "CASE",
              "origem": "neural_borda"}], None)
        self.assertEqual(saida[0][:2], (s, s + len(longo)))
        self.assertEqual(stats["borda_ampliada_mesmo_numero"], 1)

if __name__ == "__main__":
    unittest.main()
