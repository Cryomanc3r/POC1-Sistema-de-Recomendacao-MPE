"""Parâmetros ajustáveis do protótipo (POC I).

ATENÇÃO — LEIA ANTES DE USAR OS RESULTADOS
------------------------------------------
Os valores de SETORES, MODALIDADES, PERFIS e dos parâmetros de risco abaixo são
PLACEHOLDERS ILUSTRATIVOS, escolhidos para o protótipo produzir resultados com
ordem de grandeza plausível. NÃO são dados empíricos.

Na etapa de calibração (POC II) cada grupo deve ser substituído por uma fonte
citável, por exemplo:
  * margens e retorno por setor  -> IBGE (PAC/PAS/PIA), SEBRAE, Damodaran;
  * taxas e prazos por modalidade -> Banco Central (SGS / estatísticas de crédito)
                                     ou a tabela de preços do banco parceiro;
  * limites de porte              -> legislação vigente (conferir a data!).

Tudo aqui é dado puro (dicionários e números): editar este arquivo não exige
mexer na lógica do modelo.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Porte empresarial
# ---------------------------------------------------------------------------
# Receita bruta anual (R$). Referência: LC 123/2006 (Estatuto da ME/EPP).
# CONFERIR a vigência dos valores antes de citar no relatório (o limite do MEI,
# em especial, é alvo recorrente de projetos de lei).
LIMITE_MEI = 81_000.0
LIMITE_ME = 360_000.0
LIMITE_EPP = 4_800_000.0

# Critério SEBRAE por número de funcionários (pessoas ocupadas).
LIMITES_SEBRAE = {
    "industria": {"micro": 19, "pequena": 99},
    "comercio_servicos": {"micro": 9, "pequena": 49},
}

# Prêmio de risco de crédito somado à taxa, por porte (a.a.). Placeholder.
SPREAD_PORTE = {"MEI": 0.040, "ME": 0.030, "EPP": 0.015, "Acima de EPP": 0.010}

# Probabilidade anual de inadimplência "de base" por porte (com endividamento nulo).
PD_BASE_PORTE = {"MEI": 0.050, "ME": 0.040, "EPP": 0.030, "Acima de EPP": 0.020}

# ---------------------------------------------------------------------------
# Setores (parâmetros ilustrativos)
# ---------------------------------------------------------------------------
# grupo               : grupo SEBRAE para o critério de funcionários
# margem_ebitda       : margem EBITDA/faturamento típica (usada no gerador de dados)
# necessidade_capital : demanda por capital adicional, como fração do faturamento
# retorno_marginal    : retorno anual da 1ª faixa de capital novo (a.a.)
# ativos_tangiveis    : fração do faturamento em ativos tangíveis (gerador de dados)
# volatilidade_ebitda : desvio-padrão relativo do EBITDA (Monte Carlo)
# multiplo_ev         : múltiplo EV/EBITDA usado para dimensionar a perda por insolvência
# fat_por_funcionario : faturamento anual médio por funcionário (gerador de dados)
SETORES = {
    "Alimentação": dict(
        grupo="comercio_servicos", margem_ebitda=0.10, necessidade_capital=0.25,
        retorno_marginal=0.38, ativos_tangiveis=0.20, volatilidade_ebitda=0.25,
        multiplo_ev=3.5, fat_por_funcionario=130_000),
    "Comércio varejista": dict(
        grupo="comercio_servicos", margem_ebitda=0.08, necessidade_capital=0.30,
        retorno_marginal=0.34, ativos_tangiveis=0.25, volatilidade_ebitda=0.22,
        multiplo_ev=3.5, fat_por_funcionario=190_000),
    "Serviços": dict(
        grupo="comercio_servicos", margem_ebitda=0.15, necessidade_capital=0.12,
        retorno_marginal=0.40, ativos_tangiveis=0.08, volatilidade_ebitda=0.22,
        multiplo_ev=4.0, fat_por_funcionario=110_000),
    "Saúde": dict(
        grupo="comercio_servicos", margem_ebitda=0.20, necessidade_capital=0.20,
        retorno_marginal=0.36, ativos_tangiveis=0.30, volatilidade_ebitda=0.15,
        multiplo_ev=5.0, fat_por_funcionario=190_000),
    "Indústria": dict(
        grupo="industria", margem_ebitda=0.13, necessidade_capital=0.35,
        retorno_marginal=0.32, ativos_tangiveis=0.45, volatilidade_ebitda=0.20,
        multiplo_ev=4.5, fat_por_funcionario=115_000),
    "Tecnologia": dict(
        grupo="comercio_servicos", margem_ebitda=0.25, necessidade_capital=0.10,
        retorno_marginal=0.50, ativos_tangiveis=0.05, volatilidade_ebitda=0.30,
        multiplo_ev=6.0, fat_por_funcionario=150_000),
}

# Retorno decrescente do capital novo: (largura da faixa como fração da
# necessidade de capital, multiplicador do retorno da 1ª faixa). Depois da última
# faixa o capital adicional rende zero. É o que torna o benefício CÔNCAVO.
FORMATO_RETORNO = [(0.4, 1.00), (0.4, 0.60), (0.4, 0.25)]

# ---------------------------------------------------------------------------
# Regime tributário -> benefício fiscal da dívida (Trade-Off clássico)
# ---------------------------------------------------------------------------
# No Simples Nacional e no Lucro Presumido os juros não reduzem a base de
# cálculo do imposto: o "escudo fiscal" da Teoria do Trade-Off é ~0 para a
# maioria das MPEs. Só o Lucro Real o recebe. Isso é uma decisão de modelagem
# importante e deve ser discutida no relatório.
ALIQUOTA_ESCUDO_FISCAL = {
    "Simples Nacional": 0.0,
    "Lucro Presumido": 0.0,
    "Lucro Real": 0.34,
}

# ---------------------------------------------------------------------------
# Catálogo de modalidades de crédito (placeholder; trocar pela tabela do banco)
# ---------------------------------------------------------------------------
# taxa_aa = Selic + spread + premio_prazo * anos_acima_de_12_meses + SPREAD_PORTE
# tarifa_pct   : tarifa proporcional ao principal (cobrada uma vez)
# tarifa_fixa  : tarifa fixa por contrato, em R$ (cobrada uma vez)
# garantia_pct : fração do principal que exige garantia adicional da empresa
# teto_fat     : valor máximo da operação, como fração do faturamento anual
# ticket_min   : valor mínimo da operação (R$)
MODALIDADES = [
    dict(nome="Capital de giro livre", prazos=(12, 24, 36), spread=0.12,
         premio_prazo=0.010, tarifa_pct=0.010, tarifa_fixa=300.0,
         garantia_pct=0.00, teto_fat=0.25, ticket_min=5_000.0),
    dict(nome="Capital de giro com fundo garantidor", prazos=(24, 36, 48), spread=0.08,
         premio_prazo=0.008, tarifa_pct=0.015, tarifa_fixa=500.0,
         garantia_pct=0.20, teto_fat=0.30, ticket_min=10_000.0),
    dict(nome="Financiamento de investimento", prazos=(36, 48, 60), spread=0.05,
         premio_prazo=0.006, tarifa_pct=0.010, tarifa_fixa=800.0,
         garantia_pct=0.50, teto_fat=0.35, ticket_min=20_000.0),
    dict(nome="Antecipação de recebíveis", prazos=(6,), spread=0.22,
         premio_prazo=0.000, tarifa_pct=0.005, tarifa_fixa=0.0,
         garantia_pct=1.00, teto_fat=0.15, ticket_min=3_000.0),
]

# ---------------------------------------------------------------------------
# Perfis de risco (política de crédito)
# ---------------------------------------------------------------------------
# icsd_min          : ICSD mínimo no cenário base (EBITDA / serviço da dívida)
# icsd_estresse_min : ICSD mínimo com o EBITDA sob choque
# div_ebitda_max    : dívida total / EBITDA máxima
# choque_ebitda     : queda do EBITDA no cenário de estresse
# aversao           : multiplica a perda esperada por insolvência (aversão a risco)
PERFIS = {
    "Conservador": dict(icsd_min=2.00, icsd_estresse_min=1.20, div_ebitda_max=2.5,
                        choque_ebitda=0.20, aversao=1.5),
    "Moderado": dict(icsd_min=1.50, icsd_estresse_min=1.10, div_ebitda_max=3.5,
                     choque_ebitda=0.20, aversao=1.0),
    "Arrojado": dict(icsd_min=1.25, icsd_estresse_min=1.00, div_ebitda_max=4.5,
                     choque_ebitda=0.20, aversao=0.7),
}

# ---------------------------------------------------------------------------
# Cenário macro e parâmetros de risco
# ---------------------------------------------------------------------------
SELIC_AA = 0.1375          # PLACEHOLDER. Atualizar pela série 432 do BCB (SGS).
TETO_DIV_FATURAMENTO = 0.60   # dívida total / faturamento anual
PD_INCLINACAO = 0.35     # 'a' em PD(u) = pd_base + a * u^expoente
PD_EXPOENTE = 3.0        # >1 => convexa (risco acelera com a alavancagem)
PERDA_FRACAO = 0.50      # fração do valor da empresa perdida em caso de insolvência
