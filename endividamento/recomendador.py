"""Motor de recomendação: orquestra porte -> ofertas -> otimização -> diagnóstico."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd

from .heuristica import resolver_guloso
from .modelos import Cenario, Empresa, PerfilRisco, Recomendacao
from .ofertas import gerar_ofertas
from .otimizacao import (avaliar_plano, construir_modelo, precos_sombra, resolver_milp,
                         verificar_restricoes, viavel)
from .porte import classificar_porte
from .simulacao import resumo_risco, simular_icsd

BACKENDS = ("highs", "guloso")


def _fmt(v: float) -> str:
    return f"R$ {v:,.0f}".replace(",", ".")


def recomendar(empresa: Empresa, perfil: Optional[PerfilRisco] = None,
               cenario: Optional[Cenario] = None, backend: str = "highs",
               ofertas: Optional[list] = None, tempo_limite: float = 30.0,
               completo: bool = True) -> Recomendacao:
    """Calcula o endividamento ideal da empresa.

    completo=False pula capacidade máxima, preços-sombra e Monte Carlo (usado nas
    varreduras de sensibilidade, onde só importa o crédito recomendado).
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend deve ser um de {BACKENDS}")
    perfil = perfil or PerfilRisco.padrao("Moderado")
    cenario = cenario or Cenario()
    porte = classificar_porte(empresa.faturamento_anual, empresa.funcionarios, empresa.setor)
    if ofertas is None:
        ofertas = gerar_ofertas(empresa, porte, cenario)

    rec = Recomendacao(empresa=empresa, perfil=perfil, cenario=cenario, porte=porte,
                       status="ok", mensagem="", ofertas=ofertas)
    if porte.alerta:
        rec.avisos.append(porte.alerta)

    zeros = np.zeros(len(ofertas))
    if empresa.ebitda <= 0:
        rec.status = "reestruturar"
        rec.mensagem = ("EBITDA não positivo: a operação não gera caixa para servir dívida. "
                        "Nenhum crédito novo é recomendável sem antes recuperar a geração de caixa.")
        return rec

    rec.metricas_atual = avaliar_plano(empresa, ofertas, zeros, perfil, cenario)

    # --- Diagnóstico da situação atual: a empresa já viola a política? -------------
    restr0 = verificar_restricoes(empresa, ofertas, zeros, perfil, cenario)
    if not viavel(restr0):
        violadas = [r.nome for r in restr0 if r.folga < 0]
        ctx_e0 = empresa.ebitda
        alvo = min(ctx_e0 / perfil.icsd_min,
                   ctx_e0 * (1 - perfil.choque_ebitda) / perfil.icsd_estresse_min)
        reducao = max(0.0, empresa.servico_divida_anual - alvo)
        rec.status = "reestruturar"
        rec.restricoes = restr0
        rec.metricas_atual["reducao_servico_necessaria"] = reducao
        rec.mensagem = ("A empresa já está acima do endividamento admitido pelo perfil "
                        f"{perfil.nome} ({', '.join(violadas)}). Antes de captar, é preciso "
                        f"reduzir o serviço da dívida em cerca de {_fmt(reducao)} por ano "
                        "(renegociação, alongamento de prazo ou amortização).")
        return rec

    if not ofertas:
        rec.status = "sem_credito"
        rec.mensagem = "Nenhuma oferta do catálogo é compatível com o porte da empresa."
        return rec

    # --- Otimização -------------------------------------------------------------
    modelo = construir_modelo(empresa, ofertas, perfil, cenario, "ideal")
    if backend == "guloso":
        sol = resolver_guloso(empresa, ofertas, perfil, cenario)
    else:
        sol = resolver_milp(modelo, backend, tempo_limite)
    if not sol.ok:
        raise RuntimeError(f"Solver ({backend}) não encontrou solução: {sol.status} "
                           f"{sol.mensagem}")
    rec.solucao = sol
    x = sol.x
    rec.novo_credito = float(x.sum())
    rec.plano = [(o, float(xi)) for o, xi in zip(ofertas, x) if xi > 1e-6]
    rec.metricas_ideal = avaliar_plano(empresa, ofertas, x, perfil, cenario)
    rec.ganho_liquido = rec.metricas_ideal["ganho_liquido"]
    rec.restricoes = verificar_restricoes(empresa, ofertas, x, perfil, cenario)

    if completo:
        backend_cap = "highs" if backend == "guloso" else backend
        modelo_cap = construir_modelo(empresa, ofertas, perfil, cenario, "capacidade")
        sol_cap = resolver_milp(modelo_cap, backend_cap, tempo_limite)
        rec.solucao_capacidade = sol_cap
        if sol_cap.ok:
            rec.capacidade_maxima = float(sol_cap.x.sum())
            rec.metricas_maximo = avaliar_plano(empresa, ofertas, sol_cap.x, perfil, cenario)
        if backend != "guloso":
            rec.precos_sombra = precos_sombra(modelo, sol)
        for chave, plano in (("atual", zeros), ("ideal", x),
                             ("maximo", sol_cap.x if sol_cap.ok else None)):
            if plano is None:
                continue
            metr = getattr(rec, f"metricas_{chave}")
            sim = simular_icsd(empresa, metr["servico_total"])
            metr.update(resumo_risco(sim, perfil.icsd_min))

    if rec.novo_credito <= 1e-6:
        rec.status = "sem_credito"
        rec.mensagem = ("Com os parâmetros atuais, o custo do crédito e o risco adicional "
                        "superam o retorno esperado do capital: a recomendação é NÃO contratar "
                        "novo crédito agora.")
    else:
        partes = [f"{o.modalidade} ({o.prazo_meses} meses, {o.taxa_aa:.1%} a.a.): {_fmt(v)}"
                  for o, v in rec.plano]
        m = rec.metricas_ideal
        rec.mensagem = (f"Contratar cerca de {_fmt(rec.novo_credito)} em novo crédito — "
                        + "; ".join(partes)
                        + f". A dívida total passa a {m['div_faturamento']:.0%} do faturamento "
                        f"({m['div_ebitda']:.1f}x o EBITDA), com ICSD de {m['icsd_base']:.2f}.")
    return rec


# ---------------------------------------------------------------------------
# Curva de trade-off (benefício x risco) a partir do próprio modelo
# ---------------------------------------------------------------------------
def curva_tradeoff(empresa: Empresa, perfil: PerfilRisco, cenario: Cenario, ofertas: list,
                   capacidade: float, n_pontos: int = 41) -> pd.DataFrame:
    """Para cada nível de crédito novo X, resolve o MILP com sum(x) = X e devolve a
    decomposição do ganho: retorno líquido do crédito, perda esperada incremental
    por insolvência e ganho líquido. O máximo da coluna `ganho` é o ponto ideal."""
    linhas = []
    for X in np.linspace(0.0, capacidade, n_pontos):
        if X <= 1e-6:
            x = np.zeros(len(ofertas))
        else:
            sol = resolver_milp(construir_modelo(empresa, ofertas, perfil, cenario, "ideal",
                                                 total_fixo=X), "highs")
            if not sol.ok:
                continue
            x = sol.x
        a = avaliar_plano(empresa, ofertas, x, perfil, cenario)
        linhas.append(dict(
            credito=X, retorno_liquido=a["retorno_capital"] - a["custo_financeiro"] - a["custo_fixo"],
            perda_incremental=a["perda_incremental"], ganho=a["ganho_liquido"],
            icsd=a["icsd_base"], div_faturamento=a["div_faturamento"]))
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Análise de sensibilidade
# ---------------------------------------------------------------------------
PARAMETROS_SENSIBILIDADE = {
    "icsd_min": ("perfil", "ICSD mínimo"),
    "choque_ebitda": ("perfil", "Choque no EBITDA"),
    "margem_ebitda": ("empresa", "Margem EBITDA"),
    "selic_aa": ("cenario", "Selic (a.a.)"),
    "divida_atual": ("empresa", "Dívida atual (R$)"),
}


def _aplicar(nome: str, valor: float, empresa: Empresa, perfil: PerfilRisco, cenario: Cenario):
    alvo = PARAMETROS_SENSIBILIDADE[nome][0]
    if alvo == "perfil":
        perfil = replace(perfil, **{nome: valor})
    elif alvo == "empresa":
        if nome == "divida_atual" and empresa.divida_atual > 0:
            # mantém o prazo médio implícito: serviço escala com o saldo
            empresa = replace(empresa, divida_atual=valor,
                              servico_divida_anual=empresa.servico_divida_anual
                              * valor / empresa.divida_atual)
        else:
            empresa = replace(empresa, **{nome: valor})
    else:
        cenario = replace(cenario, **{nome: valor})
    return empresa, perfil, cenario


def grade_sensibilidade(empresa: Empresa, perfil: PerfilRisco, cenario: Cenario,
                        nome_x: str, valores_x, nome_y: str, valores_y,
                        backend: str = "highs") -> np.ndarray:
    """Crédito ideal (R$) para cada par de valores; NaN onde a empresa precisaria
    se reestruturar (política já violada)."""
    grade = np.full((len(valores_y), len(valores_x)), np.nan)
    for j, vy in enumerate(valores_y):
        for i, vx in enumerate(valores_x):
            e, p, c = _aplicar(nome_x, vx, empresa, perfil, cenario)
            e, p, c = _aplicar(nome_y, vy, e, p, c)
            rec = recomendar(e, p, c, backend=backend, completo=False)
            if rec.status != "reestruturar":
                grade[j, i] = rec.novo_credito
    return grade
