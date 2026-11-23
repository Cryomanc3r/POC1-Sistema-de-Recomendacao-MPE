"""Simulação de Monte Carlo do ICSD sob incerteza no EBITDA."""

from __future__ import annotations

import numpy as np

from .modelos import Empresa


def simular_icsd(empresa: Empresa, servico_total: float, n: int = 5_000,
                 seed: int = 42) -> np.ndarray:
    """Sorteia EBITDAs lognormais (média preservada, volatilidade do setor) e devolve
    o ICSD resultante para um dado serviço da dívida anual."""
    if servico_total <= 0:
        return np.full(n, np.inf)
    sigma = empresa.parametros_setor["volatilidade_ebitda"]
    rng = np.random.default_rng(seed)
    fatores = rng.lognormal(mean=-0.5 * sigma ** 2, sigma=sigma, size=n)
    return empresa.ebitda * fatores / servico_total


def resumo_risco(icsd_simulado: np.ndarray, icsd_min: float) -> dict:
    if np.isinf(icsd_simulado).all():
        # sem serviço de dívida o ICSD é infinito em todo sorteio; np.percentile de um vetor
        # só de infinitos devolveria NaN (com aviso), então o valor é dado diretamente
        mediana = p10 = float("inf")
    else:
        mediana = float(np.median(icsd_simulado))
        p10 = float(np.percentile(icsd_simulado, 10))
    return dict(
        prob_icsd_menor_1=float(np.mean(icsd_simulado < 1.0)),
        prob_abaixo_politica=float(np.mean(icsd_simulado < icsd_min)),
        mediana=mediana,
        p10=p10,
    )
