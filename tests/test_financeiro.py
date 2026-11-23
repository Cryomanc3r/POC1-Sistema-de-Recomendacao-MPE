"""Matemática financeira: cada teste usa uma identidade independente da implementação."""
import math
import unittest

import numpy as np

from endividamento.financeiro import dpd_du, fator_servico_anual, icsd, pd_anual, taxa_mensal


class TestTaxaMensal(unittest.TestCase):
    def test_composicao_volta_a_taxa_anual(self):
        for taxa in (0.0, 0.05, 0.12, 0.30, 1.0):
            self.assertAlmostEqual((1 + taxa_mensal(taxa)) ** 12, 1 + taxa, places=12)


class TestFatorServicoAnual(unittest.TestCase):
    def test_valor_presente_das_parcelas_e_o_principal(self):
        """Identidade da anuidade: VP das n parcelas, à taxa do contrato, = R$ 1 de principal."""
        for taxa in (0.08, 0.1865, 0.30):
            for n in (1, 6, 24, 60):
                parcela = fator_servico_anual(taxa, n) / 12.0
                j = taxa_mensal(taxa)
                vp = sum(parcela / (1 + j) ** m for m in range(1, n + 1))
                self.assertAlmostEqual(vp, 1.0, places=10, msg=f"taxa={taxa} n={n}")

    def test_taxa_zero_divide_o_principal_igualmente(self):
        self.assertAlmostEqual(fator_servico_anual(0.0, 24), 12.0 / 24.0, places=12)

    def test_prazo_de_um_mes_paga_principal_mais_juros_uma_vez(self):
        taxa = 0.20
        self.assertAlmostEqual(fator_servico_anual(taxa, 1), 12.0 * (1 + taxa_mensal(taxa)), places=12)

    def test_prazo_curto_pesa_mais_no_caixa_que_prazo_longo(self):
        f = [fator_servico_anual(0.25, n) for n in (6, 12, 24, 48, 60)]
        self.assertTrue(all(a > b for a, b in zip(f, f[1:])), f)

    def test_prazo_curto_passa_de_um(self):
        """6 meses: a parcela anualizada supera o principal (documentado no código)."""
        self.assertGreater(fator_servico_anual(0.25, 6), 1.0)


class TestIcsd(unittest.TestCase):
    def test_razao(self):
        self.assertAlmostEqual(icsd(300.0, 150.0), 2.0)

    def test_sem_divida_e_infinito(self):
        self.assertEqual(icsd(300.0, 0.0), math.inf)


class TestPerdaConvexa(unittest.TestCase):
    def test_derivada_confere_com_diferenca_finita(self):
        h = 1e-6
        for u in (0.1, 0.5, 0.9):
            num = (pd_anual(u + h, 0.03, 0.35, 3.0) - pd_anual(u - h, 0.03, 0.35, 3.0)) / (2 * h)
            self.assertAlmostEqual(float(dpd_du(u, 0.35, 3.0)), float(num), places=6)

    def test_convexa_para_expoente_maior_que_um(self):
        u = np.linspace(0, 1.2, 25)
        p = pd_anual(u, 0.03, 0.35, 3.0)
        self.assertTrue(np.all(np.diff(p, 2) >= -1e-12))

    def test_pressao_negativa_e_cortada_em_zero(self):
        self.assertAlmostEqual(float(pd_anual(-1.0, 0.03, 0.35, 3.0)), 0.03)


if __name__ == "__main__":
    unittest.main()
