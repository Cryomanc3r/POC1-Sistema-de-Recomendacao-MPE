"""Lógica da interface, SEM dependência de Streamlit.

Tudo o que o `app.py` precisa calcular (montar a empresa a partir de um formulário,
ajustar o perfil, transformar a recomendação em tabelas) fica aqui, para poder ser
testado automaticamente. O `app.py` só desenha widgets e chama estas funções.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import config
from .modelos import Cenario, Empresa, PerfilRisco, Recomendacao
from .recomendador import PARAMETROS_SENSIBILIDADE
from .visualizacao import _num, _pct, fmt_reais

CAMPOS_PERFIL = ("icsd_min", "icsd_estresse_min", "div_ebitda_max", "choque_ebitda", "aversao")


def perfil_ajustado(nome: str, **sobrescritas: float) -> PerfilRisco:
    """Perfil padrão com alguns parâmetros trocados pelo usuário."""
    if nome not in config.PERFIS:
        raise ValueError(f"perfil desconhecido: {nome!r}")
    invalidos = set(sobrescritas) - set(CAMPOS_PERFIL)
    if invalidos:
        raise ValueError(f"parâmetros de perfil desconhecidos: {sorted(invalidos)}")
    p = replace(PerfilRisco.padrao(nome), **sobrescritas)
    if p.icsd_min <= 0 or p.icsd_estresse_min <= 0:
        raise ValueError("o ICSD mínimo precisa ser positivo")
    if not 0.0 <= p.choque_ebitda < 1.0:
        raise ValueError("o choque no EBITDA deve estar entre 0% e 100%")
    return p


def empresa_personalizada(nome: str, setor: str, faturamento_anual: float, funcionarios: int,
                          margem_ebitda: float, divida_atual: float, servico_divida_anual: float,
                          garantias_disponiveis: float, idade_anos: float,
                          regime: str = "Simples Nacional") -> Empresa:
    """Valida os campos de um formulário e devolve uma `Empresa`."""
    if setor not in config.SETORES:
        raise ValueError(f"setor desconhecido: {setor!r}")
    if regime not in config.ALIQUOTA_ESCUDO_FISCAL:
        raise ValueError(f"regime desconhecido: {regime!r}")
    if faturamento_anual <= 0:
        raise ValueError("o faturamento anual precisa ser positivo")
    if funcionarios < 0 or divida_atual < 0 or servico_divida_anual < 0 or garantias_disponiveis < 0:
        raise ValueError("funcionários, dívida, serviço da dívida e garantias não podem ser negativos")
    if (divida_atual == 0) != (servico_divida_anual == 0):
        raise ValueError("dívida atual e serviço da dívida devem ser ambos zero ou ambos positivos")
    return Empresa(nome=nome, setor=setor, faturamento_anual=float(faturamento_anual),
                   funcionarios=int(funcionarios), margem_ebitda=float(margem_ebitda),
                   divida_atual=float(divida_atual), servico_divida_anual=float(servico_divida_anual),
                   garantias_disponiveis=float(garantias_disponiveis), idade_anos=float(idade_anos),
                   regime=regime)


def _icsd_txt(v: float) -> str:
    """ICSD em pt-BR; sem serviço de dívida o índice é infinito."""
    return "sem dívida" if v == float("inf") else _num(v)


def indicadores(rec: Recomendacao) -> list[tuple[str, str, str]]:
    """(rótulo, valor, variação) dos cartões de resumo; vazio quando não há plano."""
    if rec.status != "ok":
        return []
    a, i = rec.metricas_atual, rec.metricas_ideal
    return [
        ("Novo crédito", fmt_reais(rec.novo_credito), f"teto da política: {fmt_reais(rec.capacidade_maxima)}"),
        ("Ganho líquido", fmt_reais(rec.ganho_liquido) + "/ano", "retorno − custo − perda esperada"),
        ("ICSD", _icsd_txt(i["icsd_base"]), f"hoje: {_icsd_txt(a['icsd_base'])}"),
        ("Dívida / faturamento", _pct(i["div_faturamento"], 1), f"hoje: {_pct(a['div_faturamento'], 1)}"),
        ("Prob. de ICSD < 1 (simulada)", _pct(i.get("prob_icsd_menor_1", float("nan")), 1),
         f"hoje: {_pct(a.get('prob_icsd_menor_1', float('nan')), 1)}"),
    ]


def tabela_plano(rec: Recomendacao) -> pd.DataFrame:
    cols = ["Modalidade", "Prazo (meses)", "Taxa (a.a.)", "Principal (R$)", "Serviço anual (R$)"]
    linhas = [[o.modalidade, o.prazo_meses, round(o.taxa_aa * 100, 2), round(v, 2),
               round(o.fator_servico * v, 2)] for o, v in rec.plano]
    return pd.DataFrame(linhas, columns=cols)


def tabela_restricoes(rec: Recomendacao) -> pd.DataFrame:
    """Uso × limite de cada restrição da política (as 'ativas' são as que limitam o plano)."""
    cols = ["Restrição", "Uso (R$)", "Limite (R$)", "Folga (R$)", "Limita o plano?"]
    linhas = [[r.nome, round(r.uso, 2), round(r.limite, 2), round(r.folga, 2), "sim" if r.ativa else "não"]
              for r in rec.restricoes]
    return pd.DataFrame(linhas, columns=cols)


def tabela_precos_sombra(rec: Recomendacao) -> pd.DataFrame:
    """Valor marginal de afrouxar cada restrição em R$ 1 (ganho líquido anual, em R$)."""
    cols = ["Restrição", "Ganho anual por R$ 1 de folga extra"]
    return pd.DataFrame([[k, round(v, 6)] for k, v in rec.precos_sombra.items()], columns=cols)


def valores_padrao(nome: str, empresa: Empresa, perfil: PerfilRisco, cenario: Cenario,
                   n: int = 6) -> np.ndarray:
    """Eixo padrão para a análise de sensibilidade de um parâmetro, centrado no valor atual."""
    if nome not in PARAMETROS_SENSIBILIDADE:
        raise ValueError(f"parâmetro desconhecido: {nome!r}")
    if n < 2:
        raise ValueError("a grade precisa de pelo menos 2 valores por eixo")
    if nome == "divida_atual":
        return np.round(np.linspace(0.0, 3.0 * max(empresa.divida_atual, 50_000.0), n), -3)
    if nome == "choque_ebitda":
        return np.round(np.linspace(0.0, 0.4, n), 4)
    if nome == "selic_aa":
        return np.round(np.linspace(0.08, 0.18, n), 4)
    if nome == "margem_ebitda":
        return np.round(empresa.margem_ebitda * np.linspace(0.6, 1.4, n), 4)
    return np.round(np.linspace(1.0, 2.5, n), 4)          # icsd_min


def valor_atual(nome: str, empresa: Empresa, perfil: PerfilRisco, cenario: Cenario) -> float:
    """Valor corrente do parâmetro (para marcar o ponto atual no mapa de calor)."""
    alvo = PARAMETROS_SENSIBILIDADE[nome][0]
    return float(getattr({"perfil": perfil, "empresa": empresa, "cenario": cenario}[alvo], nome))
