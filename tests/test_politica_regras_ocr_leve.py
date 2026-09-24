"""Política das regras sob OCR leve e grafias forenses comuns. Frases SINTÉTICAS
(números e nomes inventados), não copiadas de nenhum conjunto de avaliação."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

from extrair import extrair  # noqa: E402

CASOS = [
    # caput sem vírgula antes da lei
    ("normativa", "art. 47, caput da Constituição Federal"),
    ("normativa", "Art. 312, caput\ndo Código de Processo Penal"),
    # letra de OCR entre dígitos no artigo
    ("normativa", "artigo 3b2 do Código de Processo\nPenal"),
    # consoantes trocadas pelo OCR no nome da lei / súmula
    ("normativa", "art. 461, caput\nda Consolidação das Leis do Trabalbo"),
    ("normativa", "artigo 7 da Carta Magria"),
    ("normativa", "Súmula Vincularite nº 13"),
    # hifenização dentro do número da lei; diploma com ano
    ("normativa", "art. 421 da Lei nº 10-\n.406/2002"),
    ("normativa", "Art.\n1999, caput do CC/2002"),
    ("normativa", "ARTIGO 2o, caput da LC 64/90"),
    # genéricas: relator o Ministro, ano entre parênteses, OCR na âncora
    ("generica", "entendimento do TSE firmado em 2014, relator o Ministro\nFulano Beltrano"),
    ("generica", "Ag-RR do TST (2019), Rel. Min. Fulano Beltrano Ciclano De Souza Filho"),
    ("generica", "orieritação\ndo TST firmada em 2016 pela relatoria de Fulana Beltrana"),
    ("generica", "REsp do Superior Trlbunal de Justiça (2020), Rel. Min. Fulana Beltrana"),
    # ordinal no plural
    ("identificada", "Terceiros Embargos de Declaração no Agravo Interno no Recurso Especial nº 1.234.567/SP"),
]


class OcrLeve(unittest.TestCase):
    def test_span_exato(self):
        for familia, cit in CASOS:
            with self.subTest(cit=cit):
                t = f"Nos termos do {cit}, nego provimento.\n\nIII. DISPOSITIVO"
                a = t.index(cit)
                spans = [(s.inicio, s.fim, s.familia) for s in extrair(t)]
                self.assertIn((a, a + len(cit), familia), spans)

    def test_ancora_mais_proxima_vence(self):
        cit = "entendimento do STM firmado em 2018, relator o Ministro FULANO DE TAL"
        t = f"Adoto o entendimento\nfixado em {cit}, no ponto."
        a = t.index(cit)
        self.assertIn((a, a + len(cit)), [(s.inicio, s.fim) for s in extrair(t)])

    def test_inquerito_administrativo_nao_e_citacao(self):
        t = "Protocolo nº 2024.100.1\nInquérito nº 4.512/2022\nCPF 000.000.000-00\n\nVistos."
        self.assertFalse([s for s in extrair(t) if "Inquérito" in s.trecho])
        t2 = "Como no Inq 4.781/DF, o STF assentou a competência."
        self.assertTrue([s for s in extrair(t2) if s.trecho.startswith("Inq 4.781/DF")])


if __name__ == "__main__":
    unittest.main()
