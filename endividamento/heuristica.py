"""Heurística gulosa (análise marginal) para o endividamento ideal.

Ideia: partir de "nenhum crédito novo" e, a cada passo, adicionar um pequeno
incremento à oferta que mais aumenta o ganho líquido por real contratado,
respeitando as restrições de política. Para quando nenhum incremento melhora o
ganho. É rápida, simples de explicar a um gestor e dispensa solver — mas não
enxerga o conjunto: pode escolher o prazo errado de uma modalidade ou deixar de
abrir uma oferta cuja tarifa fixa só se paga com valores maiores.

Serve como linha de base: o quanto o solver melhora sobre ela quantifica o
valor da otimização exata.
"""

from __future__ import annotations

import time

import numpy as np

from .modelos import Cenario, Empresa, PerfilRisco, Solucao
from .otimizacao import (_coeficientes, avaliar_plano, limites_politica)


def resolver_guloso(empresa: Empresa, ofertas: list, perfil: PerfilRisco, cenario: Cenario,
                    passo: float | None = None, max_iter: int = 2000) -> Solucao:
    t0 = time.perf_counter()
    n = len(ofertas)
    x = np.zeros(n)
    if n == 0:
        return Solucao(status="otimo", backend="guloso", x=x, objetivo=0.0, tempo_s=0.0)

    passo = passo or max(1_000.0, 0.005 * empresa.faturamento_anual)
    coef = _coeficientes(ofertas)
    politica = limites_politica(empresa, perfil, cenario)
    modalidade_aberta: dict = {}          # modalidade -> índice da oferta escolhida
    ganho_atual = 0.0

    def inc_maximo(i: int) -> float:
        """Maior incremento viável na oferta i, a partir do plano atual."""
        o = ofertas[i]
        limite = o.ticket_max - x[i]
        for _, tipo, rhs in politica:
            a = coef[tipo][i]
            if a > 0:
                limite = min(limite, (rhs - coef[tipo] @ x) / a)
        return limite

    for _ in range(max_iter):
        melhor = None  # (ganho por real, índice, incremento, ganho total)
        for i, o in enumerate(ofertas):
            if o.modalidade in modalidade_aberta and modalidade_aberta[o.modalidade] != i:
                continue                              # um prazo por modalidade
            abrindo = x[i] <= 0.0
            inc = max(passo, o.ticket_min) if abrindo else passo
            inc = min(inc, inc_maximo(i))
            if inc <= 1e-9 or (abrindo and inc < o.ticket_min - 1e-9):
                continue
            x_teste = x.copy()
            x_teste[i] += inc
            ganho = avaliar_plano(empresa, ofertas, x_teste, perfil, cenario)["ganho_liquido"]
            delta = ganho - ganho_atual
            if delta > 1e-9 and (melhor is None or delta / inc > melhor[0]):
                melhor = (delta / inc, i, inc, ganho)
        if melhor is None:
            break
        _, i, inc, ganho_atual = melhor
        x[i] += inc
        modalidade_aberta[ofertas[i].modalidade] = i

    return Solucao(status="otimo", backend="guloso", x=x, objetivo=-ganho_atual,
                   tempo_s=time.perf_counter() - t0)
