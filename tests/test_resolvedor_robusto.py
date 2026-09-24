"""Leitura robusta de lei/súmula (recurso para OCR extremo). Frases sintéticas."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solucao"))

import normativos as N  # noqa: E402

CPM_290, CDC_14, CC_186, CE_276, CF_5 = 10590194, 10606184, 10718759, 10577194, 10641516
SV_10, STJ_443, TST_331 = 1289712966, 1289711022, 1431369957


class Robusto(unittest.TestCase):
    def test_reais_com_ruido_extremo(self):
        casos = {
            "A r t. 2​9 0  d O  c­ó d Ig O  p E N A\nL m i l iT a r": CPM_290,
            "art. 290 do Códlgo Perial Milltar": CPM_290,
            "ar t. 1 4  d a L ei  nº\n 8.07 B/19 g 0": CDC_14,
            "artigo l4, § lº do Código de Defcsa do Consümidor": CDC_14,
            "ARTIGO 186 da Lei nº 10.406/2O02": CC_186,
            "ARt.Z7b,§1ºDAlFiNº4.737/19b5": CE_276,
            "artigo 5 da Carta Magria": CF_5,
            "enünciado 10 da Súmüla Vlnculante": SV_10,
            "v e\nrb e te  nº 443 da  S ú mul a  d o  Su\np r emo T ri b un": STJ_443,
            "Súrnula nº 331 do TST": TST_331,
        }
        for t, alvo in casos.items():
            with self.subTest(t=t):
                self.assertEqual(N.resolver(t)[0], [alvo])

    def test_numero_do_artigo_nao_absorve_palavras_vizinhas(self):
        # A passada agressiva faria `go 818` -> 90818, `7, II I` -> 7111 e
        # `14-\nDa` -> 140: o número do artigo é lido primeiro sem ela.
        casos = {
            "a r ti go  81\n8, § 2 º  d a C on s ol ida ç ã o d a s  L ei s d o T r a b al h o": (818, "CLT"),
            "a r t I g o \n   1 4-\n   D a   l\n  E i   N º   8\n . 0 7 8-\n / 1 9 9 0": (14, "CDC"),
            "art, 7, II \nI da-\n CF": (7, "CF"),
        }
        for t, (art, sigla) in casos.items():
            with self.subTest(t=t):
                ids, rota = N.resolver(t)
                self.assertEqual(rota, f"robusto:lei:{sigla}")
                self.assertEqual([N.DISPOSITIVOS[i] for i in ids], [(str(art), sigla)])

    def test_inventadas_continuam_sem_id(self):
        for t in ("aRT. 2-\n.115 DO Cód\n IgO civi\n L", "a​rt455­doCódigoEl​eitoral",
                  "Súmula 979 do STF", "Súm.404/STF", "art. 5º da Lei 9.504/1997"):
            with self.subTest(t=t):
                self.assertEqual(N.resolver(t)[0], [])

    def test_lei_identificada_pelo_numero_fora_da_base_nao_e_sem_lei(self):
        # OCR quebrou `Lei` em `lE\n I`; o número da lei está lá: inventada, não incompleta.
        ids, rota = N.resolver("aRT. 7\n 1 da lE\n I Nº 1\n 2.345, De 2\n 019")
        self.assertEqual((ids, rota), ([], "robusto:lei:desconhecida"))

    def test_artigo_sem_lei_continua_incompleta(self):
        self.assertEqual(N.resolver("art. 14 desta Lei"), ([], "dispositivo_sem_lei"))


if __name__ == "__main__":
    unittest.main()
