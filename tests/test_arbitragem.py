"""Arbitragem do híbrido (regra x cabeça A x cabeça B), sem modelo: spans sintéticos."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neural.bracos import aparar_ident, arbitrar  # noqa: E402

TEXTO = ("Conforme entendimento externado no precedente do Supremo Tribunal Federal de 2025, "
         "da relatoria de NUNES MARQUES, o recurso não prospera.")
OURO = (TEXTO.index("precedente"), TEXTO.index(", o recurso"))


def cand(a, b, origem, familia="GENER"):
    return {"inicio": a, "fim": b, "familia": familia, "origem": origem}


class Arbitragem(unittest.TestCase):
    def test_sobreposicao_parcial_vira_uniao_com_consenso_de_alternativa(self):
        # A regra começa antes do ouro e foi cortada no fim; as cabeças acertam.
        # Nenhum contém o outro: a união cobre os dois pedaços (IoU com o ouro
        # >= 0,5) e o consenso e a regra ficam como alternativas, nessa ordem.
        regra = cand(TEXTO.index("entendimento"), TEXTO.index("Federal"), "regra")
        [g] = arbitrar(TEXTO, [regra, cand(*OURO, "A"), cand(*OURO, "B")])
        self.assertEqual((g["inicio"], g["fim"]), (regra["inicio"], OURO[1]))
        self.assertEqual(g["origem"], "regra+neural")
        self.assertEqual([(x["inicio"], x["fim"]) for x in g["alternativas"]],
                         [OURO, (regra["inicio"], regra["fim"])])

    def test_encoder_cortou_o_fim_de_quem_comeca_antes_da_regra(self):
        # `Processo nº TST-RR-…`: as cabeças incluem o prefixo, a regra não; o
        # encoder cortou o fim das duas. A união recupera a citação inteira.
        t = "Vide processo nº TST-RR-11450-89.2014.5.15.0006, julgado em 2020."
        a0, fim = t.index("processo"), t.index(", julgado")
        regra = cand(t.index("TST-RR"), fim, "regra", "IDENT")
        cortado = (a0, fim - 12)
        [g] = arbitrar(t, [regra, cand(*cortado, "A", "IDENT"), cand(*cortado, "B", "IDENT")])
        self.assertEqual((g["inicio"], g["fim"]), (a0, fim))

    def test_regra_inteira_vence_cabecas_cortadas_juntas(self):
        # Falha do encoder: A e B cortadas NO MESMO lugar. O consenso é falso;
        # a regra inteira contém as duas e vence.
        regra = cand(*OURO, "regra")
        cortado = (OURO[0], OURO[1] - 20)
        [g] = arbitrar(TEXTO, [regra, cand(*cortado, "A"), cand(*cortado, "B")])
        self.assertEqual((g["inicio"], g["fim"]), OURO)

    def test_regra_vence_quando_cabecas_discordam(self):
        regra = cand(*OURO, "regra")
        a = cand(OURO[0] + 3, OURO[1], "A")
        b = cand(OURO[0], OURO[1] - 5, "B")
        [g] = arbitrar(TEXTO, [regra, a, b])
        self.assertEqual((g["inicio"], g["fim"]), OURO)
        self.assertEqual(g["origem"], "regra")
        self.assertEqual(len(g["alternativas"]), 2)

    def test_span_maior_que_acrescenta_conteudo_vence_regra_truncada(self):
        regra = cand(OURO[0], OURO[0] + 20, "regra")
        a = cand(*OURO, "A")
        [g] = arbitrar(TEXTO, [regra, a])
        self.assertEqual((g["inicio"], g["fim"]), OURO)

    def test_aparar_tribunal_antes_e_depois_da_classe(self):
        t = "pelo Superior Tribunal Militar no Agravo Interno nº 8000001-11.2022.7.00.0000 do STM, e"
        cit = "Agravo Interno nº 8000001-11.2022.7.00.0000"
        a, b = aparar_ident(t, 0, t.index(", e"))
        self.assertEqual(t[a:b], cit)
        # sem número depois do prefixo, nada é aparado
        t2 = "STF no julgamento"
        self.assertEqual(aparar_ident(t2, 0, len(t2)), (0, len(t2)))

    def test_ano_de_generica_sob_ocr(self):
        from neural.bracos import _RX_ANO_OCR
        for t in ("julgado do STJ proferido em ZOZZ pela relatoria", "de 2O1S, Rel.", "(l998)", "em 2025"):
            self.assertTrue(_RX_ANO_OCR.search(t), t)
        for t in ("Superior Tribunal Militar", "Supremo Tribunal Federal", "SOBRE a Lei"):
            self.assertFalse(_RX_ANO_OCR.search(t), t)

    def test_grupos_disjuntos_ficam_separados(self):
        x = cand(0, 8, "B")
        y = cand(*OURO, "regra")
        self.assertEqual(len(arbitrar(TEXTO, [x, y])), 2)


if __name__ == "__main__":
    unittest.main()
