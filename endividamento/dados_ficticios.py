"""Dados FICTÍCIOS: empresas-fantasia e gerador de carteira sintética.

Nenhuma destas empresas existe; os números foram escolhidos para cobrir situações
distintas (folga, endividamento pesado, falta de garantias, empresa jovem...).
"""

from __future__ import annotations

import numpy as np

from . import config
from .financeiro import fator_servico_anual
from .modelos import Empresa

EMPRESAS_FANTASIA = [
    Empresa(nome="Padaria Pão Quente (fantasia)", setor="Alimentação",
            faturamento_anual=1_800_000, funcionarios=14, margem_ebitda=0.10,
            divida_atual=120_000, servico_divida_anual=54_000,
            garantias_disponiveis=250_000, idade_anos=8),
    Empresa(nome="Auto Center Silva (fantasia)", setor="Serviços",
            faturamento_anual=950_000, funcionarios=7, margem_ebitda=0.14,
            divida_atual=60_000, servico_divida_anual=26_000,
            garantias_disponiveis=180_000, idade_anos=5),
    Empresa(nome="Clínica Odonto Sorriso (fantasia)", setor="Saúde",
            faturamento_anual=2_400_000, funcionarios=12, margem_ebitda=0.22,
            divida_atual=200_000, servico_divida_anual=90_000,
            garantias_disponiveis=700_000, idade_anos=6),
    Empresa(nome="Loja Moda Centro (fantasia)", setor="Comércio varejista",
            faturamento_anual=3_200_000, funcionarios=18, margem_ebitda=0.07,
            divida_atual=520_000, servico_divida_anual=300_000,
            garantias_disponiveis=300_000, idade_anos=11),
    Empresa(nome="Metalúrgica Alfa (fantasia)", setor="Indústria",
            faturamento_anual=4_200_000, funcionarios=38, margem_ebitda=0.12,
            divida_atual=700_000, servico_divida_anual=300_000,
            garantias_disponiveis=2_000_000, idade_anos=15),
    Empresa(nome="Studio Beleza Lis (fantasia)", setor="Serviços",
            faturamento_anual=280_000, funcionarios=3, margem_ebitda=0.18,
            divida_atual=15_000, servico_divida_anual=7_000,
            garantias_disponiveis=20_000, idade_anos=1.5),
]


def gerar_carteira(n: int = 200, seed: int = 7) -> list:
    """Gera n empresas sintéticas com distribuições realistas em forma, mas
    inteiramente inventadas. Reprodutível pela semente."""
    rng = np.random.default_rng(seed)
    setores = list(config.SETORES)
    pesos = np.array([0.22, 0.28, 0.22, 0.08, 0.12, 0.08])
    empresas = []
    for i in range(n):
        setor = rng.choice(setores, p=pesos / pesos.sum())
        sp = config.SETORES[setor]

        # faturamento: lognormal truncada entre 60 mil e 4,8 milhões
        fat = float(np.clip(rng.lognormal(mean=12.9, sigma=1.1), 60_000, config.LIMITE_EPP))
        func = max(1, int(round(fat / sp["fat_por_funcionario"] * rng.lognormal(0, 0.3))))
        margem = float(np.clip(sp["margem_ebitda"] * rng.lognormal(0, 0.35), 0.02, 0.45))

        # dívida atual como fração do faturamento: maioria baixa, ~18% sem dívida e
        # ~10% já pressionadas (para exercitar o diagnóstico "reestruturar")
        div_fat = float(rng.beta(1.3, 14.0))
        if rng.random() < 0.18:
            div_fat = 0.0
        elif rng.random() < 0.12:
            div_fat = min(0.7, div_fat * 3.5 + 0.10)
        divida = div_fat * fat
        prazo_residual = int(rng.choice([18, 24, 36, 48, 60], p=[0.15, 0.25, 0.30, 0.20, 0.10]))
        taxa_atual = 0.22 + rng.uniform(0, 0.12)
        servico = divida * fator_servico_anual(taxa_atual, prazo_residual) if divida else 0.0

        empresas.append(Empresa(
            nome=f"Empresa sintética {i + 1:03d}", setor=str(setor), faturamento_anual=fat,
            funcionarios=func, margem_ebitda=margem, divida_atual=divida,
            servico_divida_anual=servico,
            garantias_disponiveis=float(sp["ativos_tangiveis"] * fat * rng.uniform(0.2, 1.2)),
            idade_anos=float(np.clip(rng.gamma(2.0, 3.5), 0.5, 40)),
            regime="Simples Nacional"))
    return empresas
