"""Motor de recomendação: diagnósticos, monotonicidade e coerência entre as saídas."""
import unittest
from dataclasses import replace

import numpy as np

from endividamento import (EMPRESAS_FANTASIA, Cenario, PerfilRisco, curva_tradeoff,
                           grade_sensibilidade, recomendar)
from endividamento.ofertas import gerar_ofertas
from endividamento.otimizacao import construir_modelo, resolver_milp, verificar_restricoes
from endividamento.porte import classificar_porte

PERFIL = PerfilRisco.padrao("Moderado")
CEN = Cenario()
POR_NOME = {e.nome.split(" (")[0]: e for e in EMPRESAS_FANTASIA}
PADARIA, LOJA, METALURGICA, CLINICA = (POR_NOME[k] for k in (
    "Padaria Pão Quente", "Loja Moda Centro", "Metalúrgica Alfa", "Clínica Odonto Sorriso"))


class TestStatus(unittest.TestCase):
    def test_ebitda_nao_positivo_manda_reestruturar(self):
        rec = recomendar(replace(PADARIA, margem_ebitda=-0.05), PERFIL, CEN)
        self.assertEqual(rec.status, "reestruturar")
        self.assertIn("EBITDA", rec.mensagem)
        self.assertEqual(rec.novo_credito, 0.0)

    def test_empresa_que_ja_viola_a_politica_e_diagnosticada(self):
        rec = recomendar(LOJA, PERFIL, CEN)
        self.assertEqual(rec.status, "reestruturar")
        self.assertGreater(rec.metricas_atual["reducao_servico_necessaria"], 0.0)

    def test_reducao_sugerida_realmente_zera_a_violacao_de_icsd(self):
        """Aplicando a redução de serviço sugerida, as duas restrições de ICSD deixam de ser violadas."""
        rec = recomendar(LOJA, PERFIL, CEN)
        red = rec.metricas_atual["reducao_servico_necessaria"]
        ajustada = replace(LOJA, servico_divida_anual=LOJA.servico_divida_anual - red)
        porte = classificar_porte(ajustada.faturamento_anual, ajustada.funcionarios, ajustada.setor)
        of = gerar_ofertas(ajustada, porte, CEN)
        restr = {r.nome: r for r in verificar_restricoes(ajustada, of, np.zeros(len(of)), PERFIL, CEN)}
        for nome in ("ICSD (cenário base)", "ICSD (cenário de estresse)"):
            self.assertGreaterEqual(restr[nome].folga, -1e-6 * max(1.0, abs(restr[nome].limite)), nome)
        # e uma redução menor não bastaria
        menor = replace(LOJA, servico_divida_anual=LOJA.servico_divida_anual - 0.9 * red)
        restr = {r.nome: r for r in verificar_restricoes(menor, of, np.zeros(len(of)), PERFIL, CEN)}
        self.assertTrue(any(restr[n].folga < 0 for n in ("ICSD (cenário base)",
                                                         "ICSD (cenário de estresse)")))

    def test_empresa_saudavel_recebe_plano_dentro_da_capacidade(self):
        rec = recomendar(PADARIA, PERFIL, CEN)
        self.assertEqual(rec.status, "ok")
        self.assertGreater(rec.novo_credito, 0.0)
        self.assertLessEqual(rec.novo_credito, rec.capacidade_maxima + 1e-6)
        self.assertAlmostEqual(sum(v for _, v in rec.plano), rec.novo_credito, places=4)

    def test_nao_captar_e_uma_resposta_valida(self):
        rec = recomendar(METALURGICA, PERFIL, CEN)
        self.assertEqual(rec.status, "sem_credito")
        self.assertGreater(rec.capacidade_maxima, 0.0)      # há folga de política, mas não compensa
        self.assertEqual(rec.plano, [])

    def test_backend_invalido(self):
        with self.assertRaises(ValueError):
            recomendar(PADARIA, PERFIL, CEN, backend="cplex")

    def test_backend_guloso_devolve_plano_viavel(self):
        rec = recomendar(PADARIA, PERFIL, CEN, backend="guloso")
        self.assertEqual(rec.status, "ok")
        self.assertTrue(all(r.folga >= -1e-6 * max(1, abs(r.limite)) for r in rec.restricoes))

    def test_modo_rapido_nao_altera_o_credito_recomendado(self):
        a = recomendar(CLINICA, PERFIL, CEN, completo=True)
        b = recomendar(CLINICA, PERFIL, CEN, completo=False)
        self.assertAlmostEqual(a.novo_credito, b.novo_credito, places=4)


class TestMonotonicidade(unittest.TestCase):
    def test_capacidade_nao_aumenta_com_icsd_minimo_maior(self):
        """Restringir mais encolhe o conjunto viável: o crédito máximo não pode subir."""
        porte = classificar_porte(CLINICA.faturamento_anual, CLINICA.funcionarios, CLINICA.setor)
        of = gerar_ofertas(CLINICA, porte, CEN)
        caps = []
        for icsd_min in np.linspace(1.1, 3.0, 8):
            p = replace(PERFIL, icsd_min=float(icsd_min))
            sol = resolver_milp(construir_modelo(CLINICA, of, p, CEN, "capacidade"), "highs")
            caps.append(sol.x.sum() if sol.ok else 0.0)
        self.assertTrue(all(a >= b - 1e-6 for a, b in zip(caps, caps[1:])), caps)
        self.assertGreater(caps[0], caps[-1])               # e a restrição de fato importa


class TestCurvaTradeoff(unittest.TestCase):
    def test_pico_da_curva_coincide_com_a_recomendacao(self):
        rec = recomendar(CLINICA, PERFIL, CEN)
        curva = curva_tradeoff(CLINICA, PERFIL, CEN, rec.ofertas, rec.capacidade_maxima, n_pontos=41)
        passo = rec.capacidade_maxima / 40
        melhor = curva.loc[curva["ganho"].idxmax()]
        self.assertLessEqual(abs(melhor["credito"] - rec.novo_credito), passo + 1.0)
        # o ótimo contínuo não pode ser pior que o melhor ponto da grade (nem muito melhor)
        self.assertGreaterEqual(rec.ganho_liquido, melhor["ganho"] - 10.0)
        self.assertLessEqual(rec.ganho_liquido - melhor["ganho"], 0.02 * rec.ganho_liquido + 10.0)

    def test_perda_esperada_cresce_com_o_credito(self):
        rec = recomendar(CLINICA, PERFIL, CEN)
        curva = curva_tradeoff(CLINICA, PERFIL, CEN, rec.ofertas, rec.capacidade_maxima, n_pontos=21)
        self.assertTrue(np.all(np.diff(curva["perda_incremental"]) >= -1e-6))


class TestSensibilidade(unittest.TestCase):
    def test_grade_tem_forma_e_marca_inviaveis_com_nan(self):
        xs = np.array([1.25, 1.75, 2.25])
        ys = np.array([0.0, 0.20])
        g = grade_sensibilidade(CLINICA, PERFIL, CEN, "icsd_min", xs, "choque_ebitda", ys)
        self.assertEqual(g.shape, (2, 3))
        self.assertTrue(np.isfinite(g).any())
        # exigência absurda de ICSD: a empresa já viola a política -> NaN
        g2 = grade_sensibilidade(LOJA, PERFIL, CEN, "icsd_min", np.array([1.5, 5.0]),
                                 "choque_ebitda", np.array([0.2]))
        self.assertTrue(np.isnan(g2).all())


if __name__ == "__main__":
    unittest.main()
