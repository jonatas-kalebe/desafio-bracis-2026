"""Súmulas e dispositivos vêm da base RECEBIDA, não do db de desenvolvimento.

A avaliação final roda sobre outro .db. Estes testes usam registros sintéticos no
formato do release v2 (cabeçalho "Súmula n. 83 do STJ" / "Artigo 276 da Lei nº
4.737, de ...") e, se o db de desenvolvimento estiver disponível, conferem que a
leitura automática reproduz exatamente as tabelas fixas.
"""
from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

import normativos as N  # noqa: E402
from caminhos import banco  # noqa: E402

BASE_NOVA = [
    (1, "sumula", "STJ", "Súmula n. 7 do STJ\nDIREITO PROCESSUAL\nA pretensão de simples reexame de prova..."),
    (2, "sumula", "STF", "Súmula Vinculante n. 13 do STF\nADMINISTRATIVO\nA nomeação de cônjuge..."),
    (3, "dispositivo", None, "Artigo 121 do Decreto-Lei nº 2.848, de 7 de dezembro de 1940\nArt. 121. Matar alguem:"),
    (4, "dispositivo", None, "Artigo 11 da Lei nº 9.504, de 30 de setembro de 1997\nArt. 11. Os partidos..."),
    (5, "dispositivo", None, "Artigo 37 da Constituição Federal de 1988\nArt. 37. A administração pública..."),
    (6, "dispositivo", None, "Artigo 1.040 da Lei nº 13.105, de 16 de março de 2015\nArt. 1.040. Publicado..."),
    (7, "dispositivo", None, "Artigo 35 da Lei Complementar nº 35, de 14 de março de 1979\nArt. 35. São deveres..."),
]


class BaseRecebida(unittest.TestCase):
    def setUp(self):
        self._s, self._d = dict(N.SUMULAS), dict(N.DISPOSITIVOS)

    def tearDown(self):
        N.SUMULAS.clear(); N.SUMULAS.update(self._s)
        N.DISPOSITIVOS.clear(); N.DISPOSITIVOS.update(self._d)

    def test_leitura_do_cabecalho(self):
        rel = N.carregar_da_base(BASE_NOVA)
        self.assertEqual(rel["ilegiveis"], [])
        self.assertEqual(N.SUMULAS, {1: ("STJ", 7, False), 2: ("STF", 13, True)})
        self.assertEqual(N.DISPOSITIVOS, {3: ("121", "LEI2848"), 4: ("11", "LEI9504"), 5: ("37", "CF"),
                                          6: ("1040", "CPC"), 7: ("35", "LC35")})

    def test_registros_do_db_de_dev_somem_se_a_base_nao_os_tem(self):
        N.carregar_da_base(BASE_NOVA)
        self.assertEqual(N.resolver("Súmula 83 do STJ")[0], [])
        self.assertEqual(N.resolver("art. 5º da Constituição Federal")[0], [])

    def test_resolucao_na_base_nova(self):
        N.carregar_da_base(BASE_NOVA)
        casos = {
            "Súmula 7 do STJ": [1],
            "Súmula Vinculante 13": [2],
            "art. 121 do Código Penal": [3],
            "art. 11 da Lei nº 9.504/1997": [4],
            "art. 11 da Lei das Eleições": [4],
            "art. 37 da CF/88": [5],
            "art. 1.040 do CPC": [6],
            "art. 35 da Lei Complementar nº 35/1979": [7],
            "art. 35 da LOMAN": [7],
            # lei conhecida pelo número, artigo que a base não tem
            "art. 12 da Lei nº 9.504/1997": [],
            # lei que a base não tem continua fora
            "art. 5º da Lei 8.112/1990": [],
        }
        for trecho, esperado in casos.items():
            with self.subTest(trecho=trecho):
                self.assertEqual(N.resolver(trecho)[0], esperado)

    def test_sem_lei_nova_leitura_identica(self):
        """Sem lei fora da lista fixa, `lei_citada` não reconhece lei genérica."""
        N.carregar_da_base([(5, "dispositivo", None, "Artigo 37 da Constituição Federal de 1988\n")])
        self.assertIsNone(N.lei_citada("art. 11 da Lei nº 9.504/1997"))
        self.assertIsNone(N.lei_citada("art. 121 do Código Penal"))

    def test_ocr_robusto_com_lei_generica(self):
        N.carregar_da_base(BASE_NOVA)
        self.assertEqual(N.resolver("a r t. 1 1 d a L e i n º 9.5O4/1997")[0], [4])

    @unittest.skipUnless(banco().exists(), "db de desenvolvimento ausente")
    def test_db_de_dev_reproduz_as_tabelas_fixas(self):
        con = sqlite3.connect(str(banco()))
        linhas = con.execute("select id, natureza, tribunal, texto from documentos "
                             "where natureza != 'acordao'").fetchall()
        con.close()
        rel = N.carregar_da_base(linhas)
        self.assertEqual(rel["ilegiveis"], [])
        self.assertEqual(N.SUMULAS, N._SUMULAS_DEV)
        self.assertEqual(N.DISPOSITIVOS, N._DISPOSITIVOS_DEV)
        # e sem depender da reserva: a leitura do cabeçalho sozinha já basta
        for id_, nat, trib, texto in linhas:
            lido = N.ler_sumula(texto, trib) if nat == "sumula" else N.ler_dispositivo(texto)
            with self.subTest(id=id_):
                self.assertEqual(lido, (N._SUMULAS_DEV if nat == "sumula" else N._DISPOSITIVOS_DEV)[id_])


if __name__ == "__main__":
    unittest.main()
