"""Treino em conjunto: formas só-regras, ruído só no número, rótulo do empilhamento."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from extrair import extrair  # noqa: E402
from neural import gramatica as G  # noqa: E402
from neural import ruido as R  # noqa: E402
from neural.conjunto import rotular  # noqa: E402


class FormasSoRegras(unittest.TestCase):
    def test_regras_extraem_toda_forma_so_regras_inteira(self):
        for t, formas in G.SO_REGRAS.items():
            for f in formas:
                for num in ("nº 1.234.567/SP", "n. 45.678 - RJ"):
                    with self.subTest(forma=f, num=num):
                        cit = f"{f} {num}"
                        texto = f"Conforme o {cit}, nego provimento."
                        a = texto.index(cit)
                        self.assertIn((a, a + len(cit)), [(s.inicio, s.fim) for s in extrair(texto)])

    def test_formas_so_regras_nao_estao_na_gramatica_do_neural(self):
        conhecidas = {e for cls in G.CLASSES.values() for e, _ in cls}
        conhecidas |= {s for cls in G.CLASSES.values() for _, ss in cls for s in ss}
        for formas in G.SO_REGRAS.values():
            for f in formas:
                self.assertNotIn(f, conhecidas)

    def test_ruido_no_numero_preserva_classe_e_digitos(self):
        rng = random.Random(3)
        for _ in range(200):
            c = G.ident_so_regras(rng)
            s, op = R.ruido_no_numero(rng, c["texto"], c["corte"])
            self.assertTrue(s.startswith(c["texto"][:c["corte"]]))
            inv = {v: k for k, v in R.DIG_OCR.items()}
            dig = "".join(inv.get(ch, ch) for ch in s[c["corte"]:] if ch.isdigit() or ch in inv)
            orig = "".join(ch for ch in c["texto"][c["corte"]:] if ch.isdigit())
            self.assertIn(orig, dig)


class Rotulo(unittest.TestCase):
    SPANS = [{"inicio": 10, "fim": 40, "familia": "IDENT", "laya": "COMPLETA"},
             {"inicio": 60, "fim": 90, "familia": "GENER", "laya": "INCOMPLETA"},
             {"inicio": 100, "fim": 120, "familia": "O", "laya": "NAO_REF"}]

    def test_iou_da_metrica(self):
        self.assertEqual(rotular(10, 40, self.SPANS), "COMPLETA")
        self.assertEqual(rotular(12, 38, self.SPANS), "COMPLETA")       # borda torta, casa
        self.assertEqual(rotular(10, 22, self.SPANS), "NAO_REF")        # truncado: IoU 0,4
        self.assertEqual(rotular(60, 85, self.SPANS), "INCOMPLETA")
        self.assertEqual(rotular(100, 120, self.SPANS), "NAO_REF")      # quase-citação
        self.assertEqual(rotular(130, 150, self.SPANS), "NAO_REF")      # prosa


if __name__ == "__main__":
    unittest.main()
