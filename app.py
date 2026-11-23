"""Interface Streamlit do protótipo POC I (DADOS FICTÍCIOS).

Executar (na raiz do projeto):
    pip install -r requirements.txt
    streamlit run app.py

Este arquivo só desenha widgets; todo o cálculo está em `endividamento/` (testado) e as
transformações para tabelas em `endividamento/interface.py` (testado, sem Streamlit).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402

from endividamento import (EMPRESAS_FANTASIA, Cenario, config, curva_tradeoff, gerar_carteira,  # noqa: E402
                           grade_sensibilidade, recomendar)
from endividamento import interface as ui  # noqa: E402
from endividamento import visualizacao as vz  # noqa: E402
from endividamento.recomendador import PARAMETROS_SENSIBILIDADE  # noqa: E402

st.set_page_config(page_title="POC I — endividamento ideal de MPEs", layout="wide")

BACKENDS = ["highs", "guloso"]
STATUS_AVISO = {"ok": st.success, "sem_credito": st.info, "reestruturar": st.warning}


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ barra lateral
st.sidebar.header("Parâmetros")
st.sidebar.caption("DADOS FICTÍCIOS — os parâmetros de `config.py` são placeholders.")

fonte = st.sidebar.radio("Empresa", ["Exemplos (fantasia)", "Personalizada"])
if fonte == "Exemplos (fantasia)":
    nomes = [e.nome for e in EMPRESAS_FANTASIA]
    empresa = EMPRESAS_FANTASIA[nomes.index(st.sidebar.selectbox("Empresa-fantasia", nomes))]
else:
    with st.sidebar.expander("Dados da empresa", expanded=True):
        setor = st.selectbox("Setor", list(config.SETORES))
        regime = st.selectbox("Regime tributário", list(config.ALIQUOTA_ESCUDO_FISCAL))
        fat = st.number_input("Faturamento anual (R$)", 1_000.0, 50_000_000.0, 1_500_000.0, 50_000.0)
        func = st.number_input("Funcionários", 0, 500, 10)
        margem = st.slider("Margem EBITDA", -0.20, 0.50, float(config.SETORES[setor]["margem_ebitda"]), 0.01)
        divida = st.number_input("Dívida atual (R$)", 0.0, 50_000_000.0, 100_000.0, 10_000.0)
        servico = st.number_input("Serviço anual da dívida (R$/ano)", 0.0, 50_000_000.0, 40_000.0, 5_000.0)
        garant = st.number_input("Garantias disponíveis (R$)", 0.0, 50_000_000.0, 200_000.0, 10_000.0)
        idade = st.number_input("Idade da empresa (anos)", 0.0, 100.0, 5.0, 0.5)
    try:
        empresa = ui.empresa_personalizada("Empresa personalizada", setor, fat, func, margem, divida,
                                           servico, garant, idade, regime)
    except ValueError as erro:
        st.sidebar.error(str(erro))
        st.stop()

perfil_nome = st.sidebar.selectbox("Perfil de risco", list(config.PERFIS), index=1)
base = config.PERFIS[perfil_nome]
with st.sidebar.expander("Ajustar política de crédito"):
    icsd_min = st.slider("ICSD mínimo (base)", 1.0, 3.0, float(base["icsd_min"]), 0.05)
    icsd_est = st.slider("ICSD mínimo (estresse)", 0.8, 2.0, float(base["icsd_estresse_min"]), 0.05)
    div_ebitda = st.slider("Dívida / EBITDA máx.", 1.0, 8.0, float(base["div_ebitda_max"]), 0.1)
    choque = st.slider("Choque no EBITDA", 0.0, 0.6, float(base["choque_ebitda"]), 0.05)
    aversao = st.slider("Aversão a risco", 0.3, 3.0, float(base["aversao"]), 0.1)
perfil = ui.perfil_ajustado(perfil_nome, icsd_min=icsd_min, icsd_estresse_min=icsd_est,
                            div_ebitda_max=div_ebitda, choque_ebitda=choque, aversao=aversao)

selic = st.sidebar.slider("Selic (a.a.)", 0.05, 0.25, float(config.SELIC_AA), 0.005, format="%.3f")
cenario = Cenario(selic_aa=selic)
backend = st.sidebar.selectbox("Solver", BACKENDS,
                               help="highs = MILP exato (scipy). guloso = heurística de comparação.")

# ------------------------------------------------------------------ corpo
st.title("Endividamento ideal de MPEs — protótipo POC I")
st.warning("**Dados fictícios.** Os resultados demonstram o funcionamento do algoritmo; não são "
           "recomendações reais de crédito.")

aba_rec, aba_sens, aba_cart, aba_sobre = st.tabs(["Recomendação", "Sensibilidade", "Carteira", "Sobre o modelo"])

with aba_rec:
    rec = recomendar(empresa, perfil, cenario, backend=backend)
    STATUS_AVISO[rec.status](f"**{vz.STATUS_ROTULO[rec.status][2:]}** — {rec.mensagem}")
    for aviso in rec.avisos:
        st.caption("⚠ " + aviso)
    st.caption(f"Porte legal: {rec.porte.legal} · critério SEBRAE: {rec.porte.sebrae}")

    cartoes = ui.indicadores(rec)
    if cartoes:
        for coluna, (rotulo, valor, detalhe) in zip(st.columns(len(cartoes)), cartoes):
            coluna.metric(rotulo, valor)
            coluna.caption(detalhe)

    curva = None
    if rec.status != "reestruturar" and rec.capacidade_maxima > 0:
        curva = curva_tradeoff(empresa, perfil, cenario, rec.ofertas, rec.capacidade_maxima, 41)
    mostrar(vz.fig_painel(rec, curva))

    if rec.plano:
        st.subheader("Plano recomendado")
        st.dataframe(ui.tabela_plano(rec), hide_index=True)
    if rec.restricoes:
        st.subheader("Restrições da política")
        st.dataframe(ui.tabela_restricoes(rec), hide_index=True)
    if rec.precos_sombra:
        st.subheader("Preços-sombra")
        st.caption("Quanto o ganho líquido anual subiria se a restrição ganhasse R$ 1 de folga. "
                   "Zero significa que a restrição não limita a decisão — como acontece na maioria dos casos "
                   "com os parâmetros-padrão.")
        st.dataframe(ui.tabela_precos_sombra(rec), hide_index=True)

with aba_sens:
    st.write("Crédito ideal (R$ mil) quando dois parâmetros variam; o ponto marcado é a situação atual. "
             "Células em cinza: a empresa já viola a política (precisaria se reestruturar).")
    nomes_param = {k: v[1] for k, v in PARAMETROS_SENSIBILIDADE.items()}
    c1, c2, c3 = st.columns(3)
    px = c1.selectbox("Eixo horizontal", list(nomes_param), format_func=nomes_param.get, index=4)
    py = c2.selectbox("Eixo vertical", list(nomes_param), format_func=nomes_param.get, index=1)
    n = c3.slider("Pontos por eixo", 3, 8, 6)
    if px == py:
        st.error("Escolha parâmetros diferentes nos dois eixos.")
    elif st.button("Calcular mapa de sensibilidade"):
        xs = ui.valores_padrao(px, empresa, perfil, cenario, n)
        ys = ui.valores_padrao(py, empresa, perfil, cenario, n)
        with st.spinner("Resolvendo uma otimização por célula..."):
            grade = grade_sensibilidade(empresa, perfil, cenario, px, xs, py, ys, backend=backend)
        atual = (ui.valor_atual(px, empresa, perfil, cenario), ui.valor_atual(py, empresa, perfil, cenario))
        mostrar(vz.fig_sensibilidade(grade, xs, ys, px, py, atual))

with aba_cart:
    st.write("Carteira **sintética** de empresas: distribuição das situações e do crédito ideal por setor.")
    c1, c2 = st.columns(2)
    n_emp = c1.slider("Empresas na carteira", 50, 500, 200, 50)
    semente = c2.number_input("Semente aleatória", 0, 10_000, 7)
    if st.button("Gerar carteira"):
        with st.spinner("Otimizando cada empresa..."):
            recs = [recomendar(e, perfil, cenario, backend=backend, completo=False)
                    for e in gerar_carteira(int(n_emp), seed=int(semente))]
        mostrar(vz.fig_carteira(recs))

with aba_sobre:
    st.markdown(
        """
**O que o protótipo faz.** Dada uma empresa, um perfil de risco e um cenário de juros, resolve um
programa linear inteiro misto que escolhe *quanto captar, em qual modalidade e em qual prazo* para
maximizar o ganho líquido anual (retorno do capital − custo financeiro − perda esperada por
insolvência), respeitando o ICSD mínimo (base e estresse), dívida/EBITDA, dívida/faturamento,
garantias e as regras de cada oferta. O benefício é côncavo (retorno decrescente) e a perda é
convexa (linearizada por cortes tangentes): é o **Trade-Off**; o **Pecking Order** entra no
custo relativo das modalidades.

**Limitações.** Parâmetros em `endividamento/config.py` são placeholders até a calibração com
dados reais (POC II).

**Uso de inteligência artificial.** Este protótipo foi desenvolvido com assistência do Claude
(Anthropic). A declaração formal exigida pelas diretrizes do trabalho está em `DECLARACAO_IA.md`
e deve ser revisada e assinada pelo autor.
"""
    )