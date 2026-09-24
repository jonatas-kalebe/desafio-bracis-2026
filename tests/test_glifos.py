"""Glifos de extração de PDF/OCR: homóglifos, fullwidth, travessões, ligaduras."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from layout import glifos, normalizar, sem_layout  # noqa: E402


class Glifos(unittest.TestCase):
    def test_homoglifo_cirilico(self):
        self.assertEqual(glifos("Rесl"), "Recl")          # е/с cirílicos

    def test_fullwidth_e_travessao(self):
        self.assertEqual(glifos("５２.４１０—SP"), "52.410-SP")

    def test_ordinal_fica(self):
        self.assertEqual(glifos("nº 12 e 1ª Turma"), "nº 12 e 1ª Turma")

    def test_mapa_volta_ao_original_com_ligadura(self):
        t = "o ﬁm do REsp 1.234"
        c, m = sem_layout(t)
        self.assertEqual(c, "o fim do REsp 1.234")
        self.assertEqual(len(c), len(m))
        i = c.index("REsp")
        self.assertEqual(t[m[i]:m[i + 3] + 1], "REsp")

    def test_ascii_puro_nao_muda(self):
        t = "REsp nº 1.234.567/SP"
        self.assertEqual(sem_layout(t), (t, list(range(len(t)))))
        self.assertEqual(normalizar("АgRg nо REsp"), "AgRg no REsp")


class Conversao(unittest.TestCase):
    """Artefatos de conversão (HTML raspado, PDF->Markdown, pdftotext)."""

    def trechos(self, t):
        from extrair import extrair
        return [s.trecho for s in extrair(t)]

    def test_entidade_html(self):
        self.assertEqual(normalizar("AgR na&#160;Rcl n.&nbsp;67.500&#8211;SP"), "AgR na Rcl n. 67.500-SP")
        self.assertEqual(self.trechos("Cito AgR na&#160;Rcl n.&nbsp;67.500&#8211;SP e mais"),
                         ["AgR na&#160;Rcl n.&nbsp;67.500&#8211;SP"])

    def test_markdown(self):
        self.assertEqual(self.trechos("o REsp nº **1.234.567**/SP e"), ["REsp nº **1.234.567**/SP"])

    def test_form_feed_e_ordinal_sobrescrito(self):
        self.assertEqual(self.trechos("o REsp\f1.234.567/SP e"), ["REsp\f1.234.567/SP"])
        self.assertEqual(self.trechos("o REsp nᵒ 1.234.567/SP e"), ["REsp nᵒ 1.234.567/SP"])

    def test_travessao_de_entidade_em_cadeia_tst(self):
        t = "na linha de TST&ndash;ED&#8211;E&ndash;ED&#8211;RR&ndash;3400-05.2011.5.21.0009; AgR"
        self.assertEqual(self.trechos(t), ["TST&ndash;ED&#8211;E&ndash;ED&#8211;RR&ndash;3400-05.2011.5.21.0009"])

    def test_nota_de_rodape_nao_gruda_no_numero(self):
        self.assertEqual(normalizar("AgR-AC 3.334/MG(2)"), "AgR-AC 3.334/MG")
        self.assertEqual(normalizar("AgInt na SS 3078/SP[5]"), "AgInt na SS 3078/SP")

    def test_mapa_consistente(self):
        t = "a&amp;b **REsp** n&ordm; 12.345 x"
        c, m = sem_layout(t)
        self.assertEqual(len(c), len(m))
        self.assertTrue(all(0 <= x < len(t) for x in m))


class Bordas(unittest.TestCase):
    """Regressões achadas pelo portão (c8) e pelo estresse v3."""

    def trechos(self, t):
        from extrair import extrair
        return [s.trecho for s in extrair(t)]

    def test_linha_intrusa_no_meio_da_classe(self):
        t = "pelo Agravo Interno no Recurso em Mandado de\no que se verifica\nSegurança 54.762/SP.\n\nIII"
        self.assertEqual(self.trechos(t),
                         ["Agravo Interno no Recurso em Mandado de\no que se verifica\nSegurança 54.762/SP"])
        self.assertTrue(self.trechos("cotejo (RECURSO EM\nHABEAS\nnesse sentido\nCORPUS 66.330/PR), impõe")[0]
                        .startswith("RECURSO EM\nHABEAS"))
        # prosa normal com palavra de classe no fim da linha continua sem citação
        self.assertEqual(self.trechos("julgou o recurso especial\nque foi interposto\nconforme a lei"), [])

    def test_juncao_de_digitos(self):
        # espaçado: `art1 37` é o art. 137 (c10 reprovou: virava art. 1º)
        self.assertEqual(normalizar("a r t 1 37, c a p u t"), "art137, caput")
        # letra da classe lida como dígito não gruda no número do processo
        self.assertEqual(normalizar("AgInl n RM5 68676/AC"), "AgInl n RM5 68676/AC")

    def test_travessao_solto_nao_vira_uf(self):
        self.assertEqual(self.trechos("o TST-RR-55957-13.2009.5.24.0061 — proferido em"),
                         ["TST-RR-55957-13.2009.5.24.0061"])

    def test_frase_seguinte_com_O_nao_e_digito(self):
        self.assertEqual(self.trechos("no mesmo sentido, RO 1715-30.2010.6.07.0000. O STF, na"),
                         ["RO 1715-30.2010.6.07.0000"])

    def test_letra_final_em_texto_espacado_continua(self):
        self.assertTrue(self.trechos("R R - 1 O 2 0 6 - B 7 . 2 0 1 7 . S . 0 3 . 0 0 2 B, a prestação")[0]
                        .endswith("2 B"))

    def test_mobilia_de_pagina_no_meio(self):
        t = "nos termos do Recurso\nDocumento assinado digitalmente\nOrdinário nº 1715-30.2010.6.07.0000/DF e"
        self.assertEqual(self.trechos(t), [t[len("nos termos do "):-2]])


if __name__ == "__main__":
    unittest.main()
