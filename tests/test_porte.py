"""Classificação de porte: fronteiras exatas dos limites configurados."""
import unittest

from endividamento import config
from endividamento.porte import classificar_porte


class TestPorteLegal(unittest.TestCase):
    def legal(self, fat):
        return classificar_porte(fat, 5, "Serviços").legal

    def test_fronteiras_de_receita(self):
        casos = [(config.LIMITE_MEI, "MEI"), (config.LIMITE_MEI + 1, "ME"),
                 (config.LIMITE_ME, "ME"), (config.LIMITE_ME + 1, "EPP"),
                 (config.LIMITE_EPP, "EPP"), (config.LIMITE_EPP + 1, "Acima de EPP")]
        for fat, esperado in casos:
            self.assertEqual(self.legal(fat), esperado, f"faturamento {fat}")

    def test_limites_configurados_sao_os_da_lc_123(self):
        """Valores de referência da LC 123/2006 (conferidos em 13/10/2026 para ME e EPP)."""
        self.assertEqual(config.LIMITE_ME, 360_000.0)
        self.assertEqual(config.LIMITE_EPP, 4_800_000.0)


class TestPorteSebrae(unittest.TestCase):
    def sebrae(self, n, setor):
        return classificar_porte(1_000_000, n, setor).sebrae

    def test_industria(self):
        self.assertEqual([self.sebrae(n, "Indústria") for n in (19, 20, 99, 100)],
                         ["Micro", "Pequena", "Pequena", "Média/Grande"])

    def test_comercio_e_servicos(self):
        for setor in ("Serviços", "Comércio varejista", "Alimentação"):
            self.assertEqual([self.sebrae(n, setor) for n in (9, 10, 49, 50)],
                             ["Micro", "Pequena", "Pequena", "Média/Grande"], setor)


class TestAlertas(unittest.TestCase):
    def test_acima_de_epp_fica_fora_do_escopo(self):
        p = classificar_porte(5_000_000, 30, "Indústria")
        self.assertFalse(p.dentro_do_escopo)
        self.assertIn("fora do escopo", p.alerta)

    def test_divergencia_receita_x_funcionarios_e_sinalizada(self):
        # R$ 2 mi (EPP) com 5 funcionários (micro pelo SEBRAE): critérios divergem
        p = classificar_porte(2_000_000, 5, "Serviços")
        self.assertEqual(p.legal, "EPP")
        self.assertFalse(p.consistente)
        self.assertIn("divergem", p.alerta)

    def test_caso_consistente_nao_tem_alerta(self):
        p = classificar_porte(1_000_000, 14, "Serviços")   # EPP e Pequena
        self.assertTrue(p.consistente)
        self.assertEqual(p.alerta, "")


if __name__ == "__main__":
    unittest.main()
