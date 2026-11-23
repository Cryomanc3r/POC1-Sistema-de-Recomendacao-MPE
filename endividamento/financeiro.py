"""Matemática financeira básica, sem dependência do resto do pacote."""

from __future__ import annotations

import math

import numpy as np


def taxa_mensal(taxa_aa: float) -> float:
    """Converte taxa efetiva anual em taxa efetiva mensal equivalente."""
    return (1.0 + taxa_aa) ** (1.0 / 12.0) - 1.0


def fator_servico_anual(taxa_aa: float, prazo_meses: int) -> float:
    """Serviço da dívida anualizado (parcela mensal x 12) por R$ 1 de principal,
    no sistema Price (parcelas iguais, sem carência).

    É o "run-rate" de caixa que o ICSD compara com o EBITDA. Para prazos curtos
    o valor passa de 1 (a parcela anualizada supera o principal), o que reflete
    corretamente o peso de caixa de operações de curto prazo.
    """
    j = taxa_mensal(taxa_aa)
    if j == 0.0:
        pmt = 1.0 / prazo_meses
    else:
        pmt = j / (1.0 - (1.0 + j) ** (-prazo_meses))
    return 12.0 * pmt


def icsd(ebitda: float, servico_divida: float) -> float:
    """Índice de Cobertura do Serviço da Dívida = EBITDA / serviço da dívida."""
    if servico_divida <= 0.0:
        return math.inf
    return ebitda / servico_divida


def pd_anual(u, pd_base: float, inclinacao: float, expoente: float):
    """Probabilidade anual de insolvência em função da pressão de caixa
    u = serviço da dívida / EBITDA sob estresse. Convexa para expoente > 1."""
    u = np.clip(u, 0.0, None)
    return pd_base + inclinacao * u ** expoente


def dpd_du(u, inclinacao: float, expoente: float):
    """Derivada de pd_anual em relação a u (usada nos cortes tangentes)."""
    u = np.clip(u, 0.0, None)
    return inclinacao * expoente * u ** (expoente - 1.0)
