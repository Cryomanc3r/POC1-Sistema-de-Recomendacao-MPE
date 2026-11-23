"""Dados fictícios: reprodutibilidade, limites plausíveis e compatibilidade com o pipeline."""
import unittest
from collections import Counter

import numpy as np

from endividamento import EMPRESAS_FANTASIA, Cenario, PerfilRisco, config, gerar_carteira, recomendar


class TestEmpresasFantasia(unittest.TestCase):
    def test_nomes_unicos_e_marcados_como_fantasia(self):
        nomes = [e.nome for e in EMPRESAS_FANTASIA]
        self.assertEqual(len(nomes), len(set(nomes)))
        self.assertTrue(all("fantasia" in n for n in nomes))

    def test_setores_existem_na_configuracao(self):
        self.assertTrue(all(e.setor in config.SETORES for e in EMPRESAS_FANTASIA))

    def test_cobrem_os_tres_resultados_possiveis(self):
        status = {recomendar(e, PerfilRisco.padrao("Moderado"), Cenario(), completo=False).status
                  for e in EMPRESAS_FANTASIA}
        self.assertEqual(status, {"ok", "sem_credito", "reestruturar"})


class TestCarteiraSintetica(unittest.TestCase):
    def test_reprodutivel_pela_semente(self):
        a, b = gerar_carteira(30, seed=9), gerar_carteira(30, seed=9)
        self.assertEqual([x.faturamento_anual for x in a], [x.faturamento_anual for x in b])
        c = gerar_carteira(30, seed=10)
        self.assertNotEqual([x.faturamento_anual for x in a], [x.faturamento_anual for x in c])

    def test_valores_dentro_dos_limites(self):
        for e in gerar_carteira(300, seed=1):
            self.assertGreaterEqual(e.faturamento_anual, 60_000)
            self.assertLessEqual(e.faturamento_anual, config.LIMITE_EPP)
            self.assertIn(e.setor, config.SETORES)
            self.assertGreaterEqual(e.funcionarios, 1)
            self.assertGreaterEqual(e.divida_atual, 0.0)
            self.assertGreaterEqual(e.servico_divida_anual, 0.0)
            self.assertEqual(e.divida_atual == 0.0, e.servico_divida_anual == 0.0)
            self.assertGreater(e.margem_ebitda, 0.0)

    def test_carteira_exercita_todos_os_diagnosticos(self):
        cont = Counter(recomendar(e, PerfilRisco.padrao("Moderado"), Cenario(), completo=False).status
                       for e in gerar_carteira(200, seed=7))
        self.assertGreater(cont["ok"], 20)
        self.assertGreater(cont["reestruturar"], 3)
        self.assertEqual(sum(cont.values()), 200)
        self.assertFalse(set(cont) - {"ok", "sem_credito", "reestruturar"})


if __name__ == "__main__":
    unittest.main()
