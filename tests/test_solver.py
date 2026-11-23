"""Corretude do otimizador (HiGHS) contra referências que NÃO usam o solver.

Referências usadas
------------------
* Fórmula fechada: com uma única oferta, a capacidade máxima é o menor quociente
  (lado direito / coeficiente) entre as restrições de política.
* Oráculo por grade: com uma única modalidade só uma oferta pode estar ativa, então o
  ótimo global é a melhor entre 3 buscas unidimensionais, avaliadas com a função de
  ganho EXATA (`avaliar_plano`, sem a aproximação por cortes).
* Propriedades do dual: folga complementar e derivada numérica do preço-sombra.

Tolerância da aproximação por cortes tangentes: medida em 53 empresas, o erro do
objetivo do modelo foi <= R$ 5,5 e <= 0,39% do ganho (sempre a favor do modelo, pois
cortes tangentes de uma função convexa a subestimam). Usamos max(R$ 10, 1% do ganho).
"""
import unittest
from dataclasses import replace

import numpy as np

from endividamento import (EMPRESAS_FANTASIA, Cenario, PerfilRisco, config, gerar_carteira,
                           gurobi_disponivel)
from endividamento.financeiro import pd_anual
from endividamento.heuristica import resolver_guloso
from endividamento.ofertas import gerar_ofertas
from endividamento.otimizacao import (N_POLITICA, _coeficientes, avaliar_plano, construir_modelo,
                                      contexto, limites_politica, precos_sombra, resolver_milp,
                                      verificar_restricoes, viavel)
from endividamento.porte import classificar_porte

PERFIL = PerfilRisco.padrao("Moderado")
CEN = Cenario()


def tol_pwl(ganho: float) -> float:
    return max(10.0, 0.01 * abs(ganho))


def _ofertas(e, catalogo=None):
    return gerar_ofertas(e, classificar_porte(e.faturamento_anual, e.funcionarios, e.setor), CEN,
                         catalogo)


def _perda_base(e) -> float:
    c = contexto(e, PERFIL, CEN)
    return c["L"] * float(pd_anual(c["P0"] / c["Es"], c["pd0"], CEN.pd_inclinacao, CEN.pd_expoente))


class TestFormulaFechadaUmaOferta(unittest.TestCase):
    def test_capacidade_milp_igual_a_formula(self):
        verificadas = 0
        for e in EMPRESAS_FANTASIA:
            if e.ebitda <= 0:
                continue
            for mod in config.MODALIDADES:
                of = _ofertas(e, [{**mod, "prazos": (mod["prazos"][-1],)}])
                if not of:
                    continue
                o = of[0]
                coef = _coeficientes(of)
                lim = [rhs / coef[tipo][0] for _, tipo, rhs in limites_politica(e, PERFIL, CEN)
                       if coef[tipo][0] > 0]
                esperado = min([o.ticket_max] + lim)
                esperado = esperado if esperado >= o.ticket_min else 0.0
                if min(lim) < 0:       # empresa já viola a política: modelo é inviável (outro teste)
                    continue
                m = construir_modelo(e, of, PERFIL, CEN, "capacidade")
                sol = resolver_milp(m, "highs")
                self.assertTrue(sol.ok, (e.nome, mod["nome"], sol.mensagem))
                self.assertAlmostEqual(sol.x[0], esperado, delta=max(1.0, 1e-6 * esperado),
                                       msg=f"{e.nome} / {mod['nome']}")
                verificadas += 1
        self.assertGreaterEqual(verificadas, 10)   # o teste realmente exercitou casos


class TestOraculoPorGrade(unittest.TestCase):
    @staticmethod
    def _melhor_na_grade(e, of, i):
        """Maximiza o ganho EXATO variando só a oferta i (grade grossa + refinamento)."""
        o = of[i]

        def ganho_e_viavel(valor):
            x = np.zeros(len(of))
            x[i] = valor
            if valor > 0 and not viavel(verificar_restricoes(e, of, x, PERFIL, CEN), tol=1e-9):
                return None
            a = avaliar_plano(e, of, x, PERFIL, CEN)["ganho_liquido"]
            return a - (o.custo_fixo_anual * 0.0)      # custo fixo já está dentro de avaliar_plano

        melhor = (0.0, 0.0)                              # (ganho, valor): "não contratar"
        grossa = np.linspace(o.ticket_min, o.ticket_max, 600)
        for v in grossa:
            g = ganho_e_viavel(v)
            if g is not None and g > melhor[0]:
                melhor = (g, v)
        if melhor[1] > 0:                                # refina em torno do melhor ponto
            passo = (o.ticket_max - o.ticket_min) / 599
            for v in np.linspace(max(o.ticket_min, melhor[1] - passo), melhor[1] + passo, 800):
                g = ganho_e_viavel(v)
                if g is not None and g > melhor[0]:
                    melhor = (g, v)
        return melhor

    def test_milp_iguala_o_otimo_global_da_grade(self):
        cat = [config.MODALIDADES[0]]                    # 3 prazos, uma modalidade
        casos = 0
        for e in EMPRESAS_FANTASIA:
            of = _ofertas(e, cat)
            if not of or e.ebitda <= 0:
                continue
            try:
                m = construir_modelo(e, of, PERFIL, CEN, "ideal")
            except ValueError:
                continue
            if not viavel(verificar_restricoes(e, of, np.zeros(len(of)), PERFIL, CEN)):
                continue
            sol = resolver_milp(m, "highs")
            self.assertTrue(sol.ok)
            g_milp = avaliar_plano(e, of, sol.x, PERFIL, CEN)["ganho_liquido"]
            g_grade = max(self._melhor_na_grade(e, of, i)[0] for i in range(len(of)))
            # (a) o MILP não pode superar o ótimo verdadeiro (a grade o aproxima por baixo)
            self.assertLessEqual(g_milp, g_grade + 0.5, e.nome)
            # (b) e não pode ficar abaixo dele além do erro da aproximação por cortes
            self.assertGreaterEqual(g_milp, g_grade - tol_pwl(g_grade), e.nome)
            casos += 1
        self.assertGreaterEqual(casos, 4)


class TestObjetivoDoModelo(unittest.TestCase):
    def test_objetivo_do_modelo_coincide_com_avaliador_exato(self):
        """modelo = -objetivo + perda base; exato = avaliar_plano. Diferem só pela aproximação."""
        n = 0
        for e in list(EMPRESAS_FANTASIA) + gerar_carteira(40, seed=3):
            if e.ebitda <= 0:
                continue
            of = _ofertas(e)
            if not of:
                continue
            try:
                m = construir_modelo(e, of, PERFIL, CEN, "ideal")
            except ValueError:
                continue
            sol = resolver_milp(m, "highs")
            if not sol.ok:
                continue
            g_modelo = -sol.objetivo + _perda_base(e)
            g_exato = avaliar_plano(e, of, sol.x, PERFIL, CEN)["ganho_liquido"]
            self.assertGreaterEqual(g_modelo - g_exato, -1e-3, e.nome)   # nunca abaixo do exato
            self.assertLessEqual(g_modelo - g_exato, tol_pwl(g_exato), e.nome)
            n += 1
        self.assertGreater(n, 30)

    def test_solucao_do_solver_respeita_todas_as_restricoes(self):
        for e in list(EMPRESAS_FANTASIA) + gerar_carteira(40, seed=5):
            if e.ebitda <= 0:
                continue
            of = _ofertas(e)
            if not of:
                continue
            try:
                m = construir_modelo(e, of, PERFIL, CEN, "ideal")
            except ValueError:
                continue
            sol = resolver_milp(m, "highs")
            if sol.ok:
                self.assertTrue(viavel(verificar_restricoes(e, of, sol.x, PERFIL, CEN)), e.nome)


class TestGulosoContraSolver(unittest.TestCase):
    def test_guloso_e_viavel_e_nao_supera_o_solver(self):
        for e in list(EMPRESAS_FANTASIA) + gerar_carteira(40, seed=3):
            if e.ebitda <= 0:
                continue
            of = _ofertas(e)
            if not of:
                continue
            try:
                m = construir_modelo(e, of, PERFIL, CEN, "ideal")
            except ValueError:
                continue
            sol = resolver_milp(m, "highs")
            if not sol.ok:
                continue
            gul = resolver_guloso(e, of, PERFIL, CEN)
            self.assertTrue(viavel(verificar_restricoes(e, of, gul.x, PERFIL, CEN)), e.nome)
            g_milp = avaliar_plano(e, of, sol.x, PERFIL, CEN)["ganho_liquido"]
            g_gul = avaliar_plano(e, of, gul.x, PERFIL, CEN)["ganho_liquido"]
            self.assertLessEqual(g_gul, g_milp + tol_pwl(g_milp), e.nome)


class TestPrecosSombra(unittest.TestCase):
    """Na calibração padrão quase nenhuma restrição de política limita o crédito (o equilíbrio
    retorno x risco limita antes), então os preços-sombra seriam todos zero e o teste vazio.
    Para exercitar o dual, cada empresa recebe um perfil APERTADO: o ICSD mínimo é escolhido
    para sobrar só R$ 8 mil/ano de serviço da dívida, de modo que a restrição de ICSD fica ativa."""

    @staticmethod
    def _perfil_apertado(e):
        c = contexto(e, PERFIL, CEN)
        return replace(PERFIL, icsd_min=c["E0"] / (c["P0"] + 8_000.0), icsd_estresse_min=0.5)

    def _casos(self):
        for e in list(EMPRESAS_FANTASIA) + gerar_carteira(60, seed=11):
            if e.ebitda <= 0:
                continue
            of = _ofertas(e)
            if not of:
                continue
            perfil = self._perfil_apertado(e)
            try:
                m = construir_modelo(e, of, perfil, CEN, "ideal")
            except ValueError:
                continue
            sol = resolver_milp(m, "highs")
            if sol.ok and sol.x.sum() > 0:
                yield e, perfil, of, m, sol

    def test_folga_complementar(self):
        """Restrição com folga tem preço-sombra zero; preço positivo exige restrição ativa."""
        com_preco = 0
        for e, perfil, of, m, sol in self._casos():
            precos = precos_sombra(m, sol)
            self.assertTrue(precos, e.nome)
            folgas = {r.nome: r for r in verificar_restricoes(e, of, sol.x, perfil, CEN)[:N_POLITICA]}
            for nome, p in precos.items():
                self.assertGreaterEqual(p, -1e-9, (e.nome, nome))
                if folgas[nome].folga > 1e-4 * max(1.0, abs(folgas[nome].limite)):
                    self.assertAlmostEqual(p, 0.0, places=6, msg=(e.nome, nome))
            com_preco += any(p > 1e-4 for p in precos.values())
        self.assertGreaterEqual(com_preco, 5, "o teste precisa exercitar restrições ativas")

    def test_preco_sombra_confere_com_derivada_numerica(self):
        """Relaxa a restrição ativa em R$ delta e compara a melhora do objetivo com preço*delta."""
        verificados = 0
        for e, perfil, of, m, sol in self._casos():
            precos = precos_sombra(m, sol)
            ativos = [(nome, p) for nome, p in precos.items() if p > 1e-4]
            if not ativos:
                continue
            nome, p = max(ativos, key=lambda t: t[1])
            linha = m.nomes_ub.index(nome)
            delta = 200.0
            m2 = construir_modelo(e, of, perfil, CEN, "ideal")
            m2.b_ub[linha] += delta
            sol2 = resolver_milp(m2, "highs")
            self.assertTrue(sol2.ok)
            melhora = sol.objetivo - sol2.objetivo
            self.assertAlmostEqual(melhora / delta, p, delta=max(0.02 * p, 5e-4), msg=(e.nome, nome))
            verificados += 1
        self.assertGreaterEqual(verificados, 5)
@unittest.skipUnless(gurobi_disponivel(), "gurobipy não instalado/licenciado neste ambiente")
class TestGurobi(unittest.TestCase):
    def test_gurobi_igual_highs(self):
        for e in EMPRESAS_FANTASIA:
            if e.ebitda <= 0:
                continue
            of = _ofertas(e)
            try:
                m = construir_modelo(e, of, PERFIL, CEN, "ideal")
            except ValueError:
                continue
            a, b = resolver_milp(m, "highs"), resolver_milp(m, "gurobi")
            if a.ok and b.ok:
                self.assertAlmostEqual(a.objetivo, b.objetivo, delta=1e-4 * max(1.0, abs(a.objetivo)))


if __name__ == "__main__":
    unittest.main()
