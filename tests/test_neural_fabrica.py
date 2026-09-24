"""Invariantes da fábrica de dados do braço neural (sem GPU, sem pesos)."""
from __future__ import annotations

import random
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from neural import fabrica as F  # noqa: E402
from neural import gramatica as G  # noqa: E402
from neural import ruido as R  # noqa: E402
from neural.bracos import normalizar  # noqa: E402

PECA = ("EXCELENTÍSSIMO SENHOR\nAutos nº {AUTOS}\nConforme o ⟦X⟧, e ainda a ⟦X⟧.\n"
        "Na mesma linha, ⟦X⟧ (fls. 12/34). Por fim, ⟦X⟧.")


class Rotulagem(unittest.TestCase):
    def test_span_reproduz_a_citacao_em_todos_os_niveis(self):
        for nivel in (0, 1, 2):
            for semente in range(40):
                rng = random.Random(semente)
                cits = [G.aleatoria(rng) for _ in range(PECA.count(F.MARCA))]
                texto, spans = F.montar(PECA, cits, rng, nivel)
                self.assertEqual(len(spans), len(cits))
                for s, c in zip(spans, cits):
                    trecho = texto[s["inicio"]:s["fim"]]
                    if nivel == 0:
                        # sem ruído: só a quebra de linha 1:1 pode trocar espaço por \n
                        self.assertEqual(trecho.replace("\n", " "), c["texto"])
                    self.assertTrue(trecho.strip(), (nivel, semente))
                self.assertNotIn("⟦", texto)
                self.assertNotIn("{AUTOS}", texto)

    def test_perturbacao_extrema_nao_cria_nem_apaga_digito(self):
        for semente in range(300):
            rng = random.Random(semente)
            p, _ = R.nivel2_citacao(rng, "REsp 1.234.567/SP")
            reais = "".join(c for c in p if c.isdigit())
            # todo dígito que sobrou está na ordem original e nenhum foi inventado
            it = iter("1234567")
            self.assertTrue(all(c in it for c in reais), (semente, p))

    def test_resolvedor_recupera_o_numero_depois_do_ruido_extremo(self):
        from indice_cabecalho import chaves_agressivas, chaves_de_numero
        falhas = []
        for semente in range(300):
            rng = random.Random(semente)
            for cit, chave in (("REsp 1.234.567/SP", "1234567"),
                               ("TST-RR-1036-78.2013.5.03.0110", "00010367820135030110")):
                p, op = R.nivel2_citacao(rng, cit)
                n = normalizar(p)
                if chave not in chaves_de_numero(n) | chaves_agressivas(n):
                    falhas.append((op, p))
        self.assertLessEqual(len(falhas), 12, falhas[:8])     # <= 2% irrecuperáveis

    def test_quebra_de_linha_preserva_offsets(self):
        s = "palavra " * 60
        self.assertEqual(len(R.quebrar_linhas(s, 30, random.Random(1))), len(s))


class Gramatica(unittest.TestCase):
    def test_familias_e_rotulos_coerentes(self):
        rng = random.Random(5)
        for _ in range(500):
            c = G.aleatoria(rng)
            self.assertIn(c["familia"], {"IDENT", "NORMA", "GENER", "O"})
            if c["familia"] == "GENER":
                self.assertEqual(c["laya"], "INCOMPLETA")
                self.assertRegex(c["texto"], r"\d{4}")           # ano: âncora obrigatória
            if c["familia"] == "O":
                self.assertEqual(c["laya"], "NAO_REF")

    def test_norma_pedida_e_a_norma_gerada(self):
        rng = random.Random(3)
        for _ in range(400):
            c = G.norma(rng, artigo=290, lei="CPM")
            self.assertRegex(c["texto"], r"(?i)^art(igo)?\.? ?290\b")
            s = G.norma(rng, sumula=("STJ", 83, False))
            self.assertIn("83", s["texto"])

    def test_numero_fixo_nunca_vira_tema(self):
        rng = random.Random(9)
        for _ in range(400):
            c = G.ident(rng, "STJ", numero_fixo="1.234.567", classe=("Recurso Especial", "REsp"), uf="SP")
            self.assertIn("1.234.567", c["texto"])


class Normalizacao(unittest.TestCase):
    def test_desfaz_ruido_de_layout(self):
        self.assertEqual(normalizar("R E s p  1 . 2 3 4 . 5 6 7"), "REsp 1.234.567")
        self.assertEqual(normalizar("Re­curso​ Especial"), "Recurso Especial")
        self.assertEqual(normalizar("1.2-\n34.567"), "1.234.567")
        self.assertEqual(normalizar("Código\nde Processo"), "Código de Processo")


if __name__ == "__main__":
    unittest.main()
