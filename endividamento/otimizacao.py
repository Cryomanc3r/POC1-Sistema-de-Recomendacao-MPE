"""Modelo de otimização do endividamento ideal (LP/MILP).

Arquitetura (a parte "híbrida" do projeto)
------------------------------------------
1. `construir_modelo` traduz o problema financeiro para uma representação
   INTERMEDIÁRIA independente de solver (`ModeloMILP`: matrizes esparsas, limites
   e flags de integralidade).
2. `resolver_milp` envia essa mesma representação a um backend:
     - "highs"  : HiGHS via scipy.optimize.milp (open source, instalação trivial).
3. `avaliar_plano` / `verificar_restricoes` recalculam o resultado de forma
   independente do solver, para validar e comparar métodos com a mesma régua.

Formulação (todas as grandezas anuais, em R$)
---------------------------------------------
Variáveis, para cada oferta o = (modalidade, prazo):
    x_o >= 0     principal contratado
    y_o in {0,1} 1 se a oferta é usada
e auxiliares  w_k (faixas de retorno do capital) e z (perda esperada por insolvência).

Maximizar o ganho líquido anual esperado:
    sum_k rho_k w_k                 retorno do capital novo (côncavo: rho_1>rho_2>...)
  - sum_o c_o x_o - sum_o f_o y_o   custo financeiro e tarifas
  - z                               perda esperada por insolvência (convexa)

Sujeito a:
    sum_k w_k = sum_o x_o,  0 <= w_k <= W_k
    L_o y_o <= x_o <= U_o y_o,      sum_{o em m} y_o <= 1   (um prazo por modalidade)
    (P0 + sum_o p_o x_o) * ICSD_min          <= EBITDA            (ICSD base)
    (P0 + sum_o p_o x_o) * ICSD_estresse_min <= EBITDA*(1-choque) (ICSD sob estresse)
    D0 + sum_o x_o <= k * EBITDA   e   D0 + sum_o x_o <= teto * faturamento
    sum_o g_o x_o <= garantias disponíveis
    z >= L * PD(u_k) + L * PD'(u_k) * (u - u_k),  u = (P0 + sum p_o x_o)/EBITDA_estresse

As últimas desigualdades são CORTES TANGENTES da função convexa de perda: como
estamos minimizando z, o conjunto de cortes é uma aproximação linear por partes
exata no limite — por isso o problema continua sendo MILP (as únicas variáveis
inteiras são os y_o).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from . import config
from .financeiro import dpd_du, icsd, pd_anual
from .modelos import Cenario, Empresa, Oferta, PerfilRisco, Restricao, Solucao
from .porte import classificar_porte

N_POLITICA = 5  # as 5 primeiras linhas de A_ub são as restrições de política


# ---------------------------------------------------------------------------
# Contexto numérico compartilhado (uma única fonte de verdade)
# ---------------------------------------------------------------------------
def aliquota_escudo(empresa: Empresa) -> float:
    return config.ALIQUOTA_ESCUDO_FISCAL.get(empresa.regime, 0.0)


def contexto(empresa: Empresa, perfil: PerfilRisco, cenario: Cenario) -> dict:
    """Grandezas derivadas usadas pelo modelo, pelo avaliador e pela heurística."""
    porte = classificar_porte(empresa.faturamento_anual, empresa.funcionarios, empresa.setor)
    e0 = empresa.ebitda
    es = e0 * (1.0 - perfil.choque_ebitda)
    pd0 = config.PD_BASE_PORTE[porte.chave_parametros] * (1.5 if empresa.idade_anos < 3 else 1.0)
    perda = (perfil.aversao * cenario.perda_fracao
             * empresa.parametros_setor["multiplo_ev"] * e0)
    return dict(E0=e0, Es=es, P0=empresa.servico_divida_anual, D0=empresa.divida_atual,
                R=empresa.faturamento_anual, tau=aliquota_escudo(empresa), pd0=pd0, L=perda,
                G=empresa.garantias_disponiveis)


def tranches_retorno(empresa: Empresa) -> list:
    """Faixas do capital novo: [(largura em R$, retorno a.a.)]; a última rende zero."""
    n = empresa.demanda_capital
    rho1 = empresa.parametros_setor["retorno_marginal"]
    faixas = [(larg * n, rho1 * mult) for larg, mult in config.FORMATO_RETORNO]
    faixas.append((np.inf, 0.0))
    return faixas


def limites_politica(empresa: Empresa, perfil: PerfilRisco, cenario: Cenario) -> list:
    """As 5 restrições de política: (nome, tipo de coeficiente, lado direito)."""
    c = contexto(empresa, perfil, cenario)
    return [
        ("ICSD (cenário base)", "servico", c["E0"] / perfil.icsd_min - c["P0"]),
        ("ICSD (cenário de estresse)", "servico",
         c["Es"] / perfil.icsd_estresse_min - c["P0"]),
        ("Dívida / EBITDA", "principal", perfil.div_ebitda_max * c["E0"] - c["D0"]),
        ("Dívida / faturamento", "principal", cenario.teto_div_faturamento * c["R"] - c["D0"]),
        ("Garantias disponíveis", "garantia", c["G"]),
    ]


def _coeficientes(ofertas: list) -> dict:
    return {
        "servico": np.array([o.fator_servico for o in ofertas]),
        "principal": np.ones(len(ofertas)),
        "garantia": np.array([o.garantia_pct for o in ofertas]),
    }


# ---------------------------------------------------------------------------
# Representação intermediária do modelo
# ---------------------------------------------------------------------------
@dataclass
class ModeloMILP:
    c: np.ndarray
    A_ub: sparse.csr_matrix
    b_ub: np.ndarray
    A_eq: sparse.csr_matrix
    b_eq: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    integralidade: np.ndarray
    nomes_ub: list
    n: int            # número de ofertas
    k: int            # número de faixas de retorno
    modo: str

    @property
    def ix_x(self):
        return np.arange(self.n)

    @property
    def ix_y(self):
        return self.n + np.arange(self.n)

    @property
    def ix_w(self):
        return 2 * self.n + np.arange(self.k)

    @property
    def ix_z(self):
        return 2 * self.n + self.k


class _Linhas:
    """Acumulador de linhas esparsas (formato COO -> CSR)."""

    def __init__(self, ncols: int):
        self.ncols, self.n = ncols, 0
        self.r, self.c, self.v, self.b, self.nomes = [], [], [], [], []

    def add(self, cols, vals, rhs: float, nome: str = ""):
        cols = np.asarray(cols)
        self.r.extend([self.n] * len(cols))
        self.c.extend(cols.tolist())
        self.v.extend(np.asarray(vals, dtype=float).tolist())
        self.b.append(float(rhs))
        self.nomes.append(nome)
        self.n += 1

    def csr(self) -> sparse.csr_matrix:
        return sparse.csr_matrix((self.v, (self.r, self.c)), shape=(self.n, self.ncols))


def construir_modelo(empresa: Empresa, ofertas: list, perfil: PerfilRisco, cenario: Cenario,
                     objetivo: str = "ideal", total_fixo: Optional[float] = None,
                     n_cortes: int = 101) -> ModeloMILP:
    """Monta o MILP.

    objetivo="ideal"      -> maximiza o ganho líquido (equilíbrio benefício x risco);
    objetivo="capacidade" -> maximiza o crédito total dentro da política (teto);
    total_fixo=X          -> fixa sum(x) = X (usado para traçar a curva de trade-off).
    """
    if objetivo not in ("ideal", "capacidade"):
        raise ValueError("objetivo deve ser 'ideal' ou 'capacidade'")
    ctx = contexto(empresa, perfil, cenario)
    if ctx["E0"] <= 0:
        raise ValueError("EBITDA não positivo: o modelo exige EBITDA > 0.")

    n = len(ofertas)
    faixas = tranches_retorno(empresa)
    k = len(faixas)
    nv = 2 * n + k + 1
    ix_x, ix_y = np.arange(n), n + np.arange(n)
    ix_w, ix_z = 2 * n + np.arange(k), 2 * n + k

    coef = _coeficientes(ofertas)
    ub_rows = _Linhas(nv)

    # 1) restrições de política (primeiras N_POLITICA linhas)
    for nome, tipo, rhs in limites_politica(empresa, perfil, cenario):
        ub_rows.add(ix_x, coef[tipo], rhs, nome)

    # 2) piso/teto por oferta ligados ao binário
    for i, o in enumerate(ofertas):
        ub_rows.add([ix_x[i], ix_y[i]], [1.0, -o.ticket_max], 0.0, f"teto {o.id}")
        ub_rows.add([ix_x[i], ix_y[i]], [-1.0, o.ticket_min], 0.0, f"piso {o.id}")

    # 3) no máximo um prazo por modalidade
    modalidades = {}
    for i, o in enumerate(ofertas):
        modalidades.setdefault(o.modalidade, []).append(i)
    for nome_mod, idx in modalidades.items():
        ub_rows.add(ix_y[idx], np.ones(len(idx)), 1.0, f"um prazo: {nome_mod}")

    # 4) cortes tangentes da perda esperada por insolvência (só no modo "ideal")
    if objetivo == "ideal":
        # Os cortes só precisam cobrir o trecho alcançável: da pressão de caixa atual
        # (u0, pois x >= 0) até o limite imposto pelas restrições de ICSD. Concentrá-los
        # ali reduz o erro da aproximação linear por partes (~ h^2 * PD'' * L / 8).
        u0 = ctx["P0"] / ctx["Es"]
        u_hi = min(ctx["E0"] / (perfil.icsd_min * ctx["Es"]), 1.0 / perfil.icsd_estresse_min)
        uk = np.linspace(u0, max(u_hi, u0 + 1e-6), n_cortes)
        pdk = pd_anual(uk, ctx["pd0"], cenario.pd_inclinacao, cenario.pd_expoente)
        dk = dpd_du(uk, cenario.pd_inclinacao, cenario.pd_expoente)
        for j in range(n_cortes):
            esc = ctx["L"] * dk[j] / ctx["Es"]
            rhs = -ctx["L"] * pdk[j] + ctx["L"] * dk[j] * uk[j] - esc * ctx["P0"]
            ub_rows.add(np.append(ix_x, ix_z), np.append(esc * coef["servico"], -1.0),
                        rhs, f"corte de risco {j}")

    # Igualdades: faixas de retorno somam o crédito total (e, opcionalmente, total fixo)
    eq_rows = _Linhas(nv)
    eq_rows.add(np.concatenate([ix_w, ix_x]),
                np.concatenate([np.ones(k), -np.ones(n)]), 0.0, "faixas = crédito")
    if total_fixo is not None:
        eq_rows.add(ix_x, np.ones(n), float(total_fixo), "crédito total fixo")

    # Função objetivo (minimização)
    c = np.zeros(nv)
    if objetivo == "ideal":
        c[ix_w] = [-rho for _, rho in faixas]
        c[ix_x] = [o.custo_anual_pct(ctx["tau"]) for o in ofertas]
        c[ix_y] = [o.custo_fixo_anual for o in ofertas]
        c[ix_z] = 1.0
    else:
        c[ix_x] = -1.0

    lb = np.zeros(nv)
    ub = np.full(nv, np.inf)
    ub[ix_x] = [o.ticket_max for o in ofertas]
    ub[ix_y] = 1.0
    ub[ix_w] = [larg for larg, _ in faixas]
    integralidade = np.zeros(nv)
    integralidade[ix_y] = 1

    return ModeloMILP(c=c, A_ub=ub_rows.csr(), b_ub=np.array(ub_rows.b),
                      A_eq=eq_rows.csr(), b_eq=np.array(eq_rows.b), lb=lb, ub=ub,
                      integralidade=integralidade, nomes_ub=ub_rows.nomes, n=n, k=k,
                      modo=objetivo)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
def resolver_milp(modelo: ModeloMILP, backend: str = "highs", tempo_limite: float = 30.0,
                  gap: float = 1e-6) -> Solucao:
    if backend == "highs":
        return _resolver_highs(modelo, tempo_limite, gap)
    raise ValueError(f"backend desconhecido: {backend!r}")


def _finalizar(modelo: ModeloMILP, v: Optional[np.ndarray], status: str, backend: str,
               obj: float, dt: float, gap: float, nos: int, msg: str) -> Solucao:
    x = None
    if v is not None:
        x = np.array(v[modelo.ix_x], dtype=float)
        x[x < 1e-6] = 0.0
    return Solucao(status=status, backend=backend, x=x, objetivo=obj, tempo_s=dt,
                   gap=gap, nos=nos, mensagem=msg, v=v)


def _resolver_highs(m: ModeloMILP, tempo_limite: float, gap: float) -> Solucao:
    restricoes = []
    if m.A_ub.shape[0] > 0:
        restricoes.append(LinearConstraint(m.A_ub, -np.inf, m.b_ub))
    if m.A_eq.shape[0] > 0:
        restricoes.append(LinearConstraint(m.A_eq, m.b_eq, m.b_eq))
    t0 = time.perf_counter()
    res = milp(c=m.c, constraints=restricoes, integrality=m.integralidade,
               bounds=Bounds(m.lb, m.ub),
               options={"time_limit": tempo_limite, "mip_rel_gap": gap, "disp": False})
    dt = time.perf_counter() - t0
    if res.x is not None and res.status in (0, 1):
        status = "otimo" if res.status == 0 else "limite_tempo"
        return _finalizar(m, res.x, status, "highs", float(res.fun), dt,
                          float(getattr(res, "mip_gap", float("nan")) or 0.0),
                          int(getattr(res, "mip_node_count", 0) or 0), res.message)
    status = "inviavel" if res.status == 2 else "erro"
    return _finalizar(m, None, status, "highs", float("nan"), dt, float("nan"), 0, res.message)


def precos_sombra(modelo: ModeloMILP, sol: Solucao) -> dict:
    """Preços-sombra das restrições de política.

    Fixa os binários na solução encontrada e resolve a relaxação LP restante;
    o dual de cada restrição diz quanto o objetivo melhoraria por unidade de
    folga adicional. Heurísticas não fornecem esta informação — é uma vantagem
    concreta da abordagem por programação matemática.
    """
    if sol.v is None:
        return {}
    lb, ub = modelo.lb.copy(), modelo.ub.copy()
    y = np.round(sol.v[modelo.ix_y])
    lb[modelo.ix_y], ub[modelo.ix_y] = y, y
    res = linprog(modelo.c, A_ub=modelo.A_ub, b_ub=modelo.b_ub,
                  A_eq=modelo.A_eq if modelo.A_eq.shape[0] else None,
                  b_eq=modelo.b_eq if modelo.A_eq.shape[0] else None,
                  bounds=np.column_stack([lb, ub]), method="highs")
    if res.status != 0:
        return {}
    marg = res.ineqlin.marginals[:N_POLITICA]
    return {modelo.nomes_ub[i]: float(-marg[i]) for i in range(N_POLITICA)}


# ---------------------------------------------------------------------------
# Avaliação independente do solver
# ---------------------------------------------------------------------------
def avaliar_plano(empresa: Empresa, ofertas: list, x, perfil: PerfilRisco,
                  cenario: Cenario) -> dict:
    """Recalcula indicadores e o ganho líquido de um plano x (principal por oferta).

    Usa a função de perda EXATA (não a aproximação por cortes), de modo que serve
    de "juiz" imparcial para comparar MILP e heurística.
    """
    ctx = contexto(empresa, perfil, cenario)
    x = np.asarray(x, dtype=float)
    total = float(x.sum())

    retorno, restante = 0.0, total
    for larg, rho in tranches_retorno(empresa):
        usado = min(restante, larg)
        retorno += rho * usado
        restante -= usado
        if restante <= 0:
            break

    custo_fin = float(sum(o.custo_anual_pct(ctx["tau"]) * xi for o, xi in zip(ofertas, x)))
    fixo = float(sum(o.custo_fixo_anual for o, xi in zip(ofertas, x) if xi > 1e-6))
    servico_novo = float(sum(o.fator_servico * xi for o, xi in zip(ofertas, x)))
    servico_total = ctx["P0"] + servico_novo

    u, u0 = servico_total / ctx["Es"], ctx["P0"] / ctx["Es"]
    pd_novo = float(pd_anual(u, ctx["pd0"], cenario.pd_inclinacao, cenario.pd_expoente))
    perda = ctx["L"] * pd_novo
    perda0 = ctx["L"] * float(pd_anual(u0, ctx["pd0"], cenario.pd_inclinacao,
                                       cenario.pd_expoente))
    divida_total = ctx["D0"] + total
    return dict(
        novo_credito=total, retorno_capital=retorno, custo_financeiro=custo_fin,
        custo_fixo=fixo, servico_novo=servico_novo, servico_total=servico_total,
        pressao_caixa=u, pd=pd_novo, perda_esperada=perda, perda_incremental=perda - perda0,
        ganho_liquido=retorno - custo_fin - fixo - (perda - perda0),
        icsd_base=icsd(ctx["E0"], servico_total), icsd_estresse=icsd(ctx["Es"], servico_total),
        divida_total=divida_total, div_faturamento=divida_total / ctx["R"],
        div_ebitda=divida_total / ctx["E0"],
    )


def verificar_restricoes(empresa: Empresa, ofertas: list, x, perfil: PerfilRisco,
                         cenario: Cenario, tol: float = 1e-6) -> list:
    """Folga de cada restrição de política e das regras por oferta, calculadas
    diretamente (sem passar pelo solver)."""
    x = np.asarray(x, dtype=float)
    coef = _coeficientes(ofertas)
    saida = []
    for nome, tipo, rhs in limites_politica(empresa, perfil, cenario):
        uso = float(coef[tipo] @ x)
        folga = rhs - uso
        saida.append(Restricao(nome, uso, rhs, folga, folga <= tol * max(1.0, abs(rhs))))

    for o, xi in zip(ofertas, x):
        if xi > 1e-6:
            if xi < o.ticket_min - 1e-4:
                saida.append(Restricao(f"ticket mínimo {o.id}", xi, o.ticket_min,
                                       xi - o.ticket_min, True))
            if xi > o.ticket_max + 1e-4:
                saida.append(Restricao(f"ticket máximo {o.id}", xi, o.ticket_max,
                                       o.ticket_max - xi, True))
    por_mod = {}
    for o, xi in zip(ofertas, x):
        if xi > 1e-6:
            por_mod[o.modalidade] = por_mod.get(o.modalidade, 0) + 1
    for nome_mod, qtd in por_mod.items():
        if qtd > 1:
            saida.append(Restricao(f"um prazo por modalidade: {nome_mod}", qtd, 1, 1 - qtd, True))
    return saida


def viavel(restricoes: list, tol: float = 1e-4) -> bool:
    return all(r.folga >= -tol * max(1.0, abs(r.limite)) for r in restricoes)