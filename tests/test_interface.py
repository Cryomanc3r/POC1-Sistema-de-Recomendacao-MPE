"""Lógica da interface (sem Streamlit) e execução do app.py com um Streamlit falso e estrito."""
import unittest
from pathlib import Path

import numpy as np

from endividamento import EMPRESAS_FANTASIA, Cenario, PerfilRisco, config, recomendar
from endividamento import interface as ui
from endividamento.recomendador import PARAMETROS_SENSIBILIDADE

from .stub_streamlit import ParadaDoApp, StreamlitFalso, executar_app

APP = Path(__file__).resolve().parent.parent / "app.py"
PERFIL, CEN = PerfilRisco.padrao("Moderado"), Cenario()
PADARIA = EMPRESAS_FANTASIA[0]


class TestPerfilEEmpresa(unittest.TestCase):
    def test_perfil_ajustado_troca_so_o_pedido(self):
        p = ui.perfil_ajustado("Conservador", icsd_min=2.5)
        base = PerfilRisco.padrao("Conservador")
        self.assertEqual(p.icsd_min, 2.5)
        self.assertEqual(p.div_ebitda_max, base.div_ebitda_max)
        self.assertEqual(ui.perfil_ajustado("Moderado"), PerfilRisco.padrao("Moderado"))

    def test_perfil_invalido(self):
        for chamada in (lambda: ui.perfil_ajustado("Ousado"),
                        lambda: ui.perfil_ajustado("Moderado", foo=1.0),
                        lambda: ui.perfil_ajustado("Moderado", icsd_min=0.0),
                        lambda: ui.perfil_ajustado("Moderado", choque_ebitda=1.0)):
            with self.assertRaises(ValueError):
                chamada()

    def _args(self, **mudancas):
        a = dict(nome="X", setor="Serviços", faturamento_anual=1e6, funcionarios=8,
                 margem_ebitda=0.15, divida_atual=100_000.0, servico_divida_anual=40_000.0,
                 garantias_disponiveis=200_000.0, idade_anos=4.0)
        a.update(mudancas)
        return a

    def test_empresa_valida_e_invalidas(self):
        e = ui.empresa_personalizada(**self._args())
        self.assertAlmostEqual(e.ebitda, 150_000.0)
        for ruim in (dict(setor="Mineração"), dict(regime="Lucro Imaginário"),
                     dict(faturamento_anual=0.0), dict(divida_atual=-1.0),
                     dict(divida_atual=0.0),               # serviço > 0 sem dívida
                     dict(servico_divida_anual=0.0)):      # dívida > 0 sem serviço
            with self.assertRaises(ValueError, msg=str(ruim)):
                ui.empresa_personalizada(**self._args(**ruim))

    def test_empresa_sem_divida_e_aceita_e_recomendavel(self):
        e = ui.empresa_personalizada(**self._args(divida_atual=0.0, servico_divida_anual=0.0))
        self.assertIn(recomendar(e, PERFIL, CEN, completo=False).status, ("ok", "sem_credito"))


class TestEmpresaSemDivida(unittest.TestCase):
    """Sem serviço de dívida o ICSD atual é infinito: nada pode virar NaN, 'inf' ou aviso."""

    def setUp(self):
        self.e = ui.empresa_personalizada("Sem dívida (teste)", "Serviços", 1_200_000, 8, 0.18,
                                          0.0, 0.0, 250_000.0, 4.0)

    def test_recomendacao_completa_sem_avisos_numericos(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")                  # RuntimeWarning vira erro
        rec = recomendar(self.e, PERFIL, CEN)
        self.assertEqual(rec.status, "ok")
        a = rec.metricas_atual
        self.assertEqual(a["icsd_base"], float("inf"))
        self.assertEqual((a["mediana"], a["p10"]), (float("inf"), float("inf")))
        self.assertEqual(a["prob_icsd_menor_1"], 0.0)
        self.assertTrue(np.isfinite(rec.metricas_ideal["p10"]))

    def test_cartoes_nao_mostram_inf(self):
        textos = " ".join(" ".join(c) for c in ui.indicadores(recomendar(self.e, PERFIL, CEN)))
        self.assertNotIn("inf", textos.replace("sem dívida", ""))
        self.assertIn("hoje: sem dívida", textos)


class TestTabelas(unittest.TestCase):
    def setUp(self):
        self.rec = recomendar(PADARIA, PERFIL, CEN)

    def test_tabela_plano_soma_o_novo_credito(self):
        t = ui.tabela_plano(self.rec)
        self.assertEqual(len(t), len(self.rec.plano))
        self.assertAlmostEqual(t["Principal (R$)"].sum(), self.rec.novo_credito, delta=0.01 * len(t))
        serv = sum(o.fator_servico * v for o, v in self.rec.plano)
        self.assertAlmostEqual(t["Serviço anual (R$)"].sum(), serv, delta=0.01 * len(t))

    def test_tabela_restricoes_e_precos_sombra(self):
        t = ui.tabela_restricoes(self.rec)
        self.assertEqual(len(t), len(self.rec.restricoes))
        self.assertTrue(set(t["Limita o plano?"]) <= {"sim", "não"})
        s = ui.tabela_precos_sombra(self.rec)
        self.assertEqual(set(s["Restrição"]), set(self.rec.precos_sombra))

    def test_indicadores_so_existem_quando_ha_plano(self):
        self.assertEqual(len(ui.indicadores(self.rec)), 5)
        reest = recomendar(EMPRESAS_FANTASIA[3], PERFIL, CEN)
        self.assertEqual(reest.status, "reestruturar")
        self.assertEqual(ui.indicadores(reest), [])
        self.assertTrue(ui.tabela_plano(reest).empty)


class TestEixosDeSensibilidade(unittest.TestCase):
    def test_cada_parametro_tem_eixo_crescente_e_atual_dentro_ou_perto(self):
        for nome in PARAMETROS_SENSIBILIDADE:
            xs = ui.valores_padrao(nome, PADARIA, PERFIL, CEN, 6)
            self.assertEqual(len(xs), 6, nome)
            self.assertTrue(np.all(np.diff(xs) > 0), nome)
            atual = ui.valor_atual(nome, PADARIA, PERFIL, CEN)
            self.assertTrue(np.isfinite(atual), nome)

    def test_valor_atual_le_da_fonte_certa(self):
        self.assertEqual(ui.valor_atual("icsd_min", PADARIA, PERFIL, CEN), PERFIL.icsd_min)
        self.assertEqual(ui.valor_atual("selic_aa", PADARIA, PERFIL, CEN), CEN.selic_aa)
        self.assertEqual(ui.valor_atual("divida_atual", PADARIA, PERFIL, CEN), PADARIA.divida_atual)

    def test_parametro_ou_tamanho_invalido(self):
        with self.assertRaises(ValueError):
            ui.valores_padrao("cor_favorita", PADARIA, PERFIL, CEN)
        with self.assertRaises(ValueError):
            ui.valores_padrao("icsd_min", PADARIA, PERFIL, CEN, 1)


class TestApp(unittest.TestCase):
    """Execução ponta a ponta do app.py com o Streamlit falso (ver tests/stub_streamlit.py)."""

    def test_stub_e_estrito(self):
        st = StreamlitFalso()
        with self.assertRaises(AttributeError):
            st.funcao_que_nao_existe("x")
        with self.assertRaises(AssertionError):
            st.slider("s", 0.0, 1.0, 5.0)           # valor fora do intervalo é erro

    def test_app_roda_para_cada_empresa_fantasia(self):
        for e in EMPRESAS_FANTASIA:
            st = executar_app(APP, {"Empresa-fantasia": e.nome})
            self.assertTrue(st.chamou("pyplot"), e.nome)
            self.assertTrue(st.chamou("tabs"), e.nome)

    def test_app_mostra_aviso_de_dados_ficticios_e_resultado(self):
        st = executar_app(APP)
        self.assertTrue(st.chamou("warning", "Dados fictícios"))
        self.assertTrue(st.chamou("success") or st.chamou("info") or st.chamou("warning", "Reestruturar"))
        self.assertTrue(st.chamou("metric", "Novo crédito"))
        self.assertTrue(st.chamou("dataframe", "Principal (R$)"))

    def test_app_com_botoes_de_sensibilidade_e_carteira(self):
        st = executar_app(APP, {"Pontos por eixo": 3, "Empresas na carteira": 50},
                          botoes={"Calcular mapa de sensibilidade", "Gerar carteira"})
        self.assertGreaterEqual(sum(1 for n, _ in st.chamadas if n == "pyplot"), 3)

    def test_app_com_cada_solver_disponivel(self):
        for backend in ("highs", "guloso"):
            st = executar_app(APP, {"Solver": backend})
            self.assertTrue(st.chamou("pyplot"), backend)

    def test_app_empresa_personalizada_valida(self):
        st = executar_app(APP, {"Empresa": "Personalizada", "Setor": "Tecnologia"})
        self.assertTrue(st.chamou("pyplot"))
        self.assertFalse(st.chamou("error"))

    def test_app_empresa_personalizada_invalida_para_com_erro(self):
        # dívida zero com serviço positivo (padrão do formulário): dado incoerente
        with self.assertRaises(ParadaDoApp):
            executar_app(APP, {"Empresa": "Personalizada", "Dívida atual (R$)": 0.0})

    def test_app_perfil_e_politica_ajustados(self):
        st = executar_app(APP, {"Perfil de risco": "Conservador", "ICSD mínimo (base)": 2.5,
                                "Selic (a.a.)": 0.18})
        self.assertTrue(st.chamou("pyplot"))

    def test_selectbox_de_perfil_cobre_todos_os_perfis(self):
        for nome in config.PERFIS:
            executar_app(APP, {"Perfil de risco": nome})


if __name__ == "__main__":
    unittest.main()
