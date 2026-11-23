"""Estruturas de dados do protótipo.

Todas são dataclasses imutáveis: para variar um parâmetro (análise de
sensibilidade) usa-se `dataclasses.replace`, sem alterar o objeto original.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import config
from .financeiro import fator_servico_anual


@dataclass(frozen=True)
class Empresa:
    """Entrada do modelo. Os campos opcionais refletem os dados que o banco
    parceiro pode (ou não) liberar; na ausência deles usamos valores setoriais."""

    nome: str
    setor: str
    faturamento_anual: float          # R$/ano
    funcionarios: int
    margem_ebitda: float              # EBITDA / faturamento
    divida_atual: float               # saldo devedor total (R$)
    servico_divida_anual: float       # parcelas anuais da dívida atual (R$/ano)
    garantias_disponiveis: float = 0.0  # garantias adicionais que a empresa pode ofertar (R$)
    idade_anos: float = 5.0
    regime: str = "Simples Nacional"
    capital_social: Optional[float] = None       # informativo (POC I não usa)
    necessidade_capital: Optional[float] = None  # R$; se None, setor x faturamento

    @property
    def ebitda(self) -> float:
        return self.faturamento_anual * self.margem_ebitda

    @property
    def parametros_setor(self) -> dict:
        return config.SETORES[self.setor]

    @property
    def demanda_capital(self) -> float:
        """Capital adicional que a empresa consegue empregar produtivamente (R$)."""
        if self.necessidade_capital is not None:
            return self.necessidade_capital
        return self.parametros_setor["necessidade_capital"] * self.faturamento_anual


@dataclass(frozen=True)
class PerfilRisco:
    nome: str
    icsd_min: float
    icsd_estresse_min: float
    div_ebitda_max: float
    choque_ebitda: float
    aversao: float

    @staticmethod
    def padrao(nome: str = "Moderado") -> "PerfilRisco":
        return PerfilRisco(nome=nome, **config.PERFIS[nome])


@dataclass(frozen=True)
class Cenario:
    selic_aa: float = config.SELIC_AA
    teto_div_faturamento: float = config.TETO_DIV_FATURAMENTO
    pd_inclinacao: float = config.PD_INCLINACAO
    pd_expoente: float = config.PD_EXPOENTE
    perda_fracao: float = config.PERDA_FRACAO


@dataclass(frozen=True)
class Oferta:
    """Uma linha do catálogo: modalidade x prazo. É também o ponto de entrada
    para dados reais — basta construir objetos Oferta a partir da tabela do banco."""

    id: str
    modalidade: str
    prazo_meses: int
    taxa_aa: float
    tarifa_pct: float
    tarifa_fixa: float
    garantia_pct: float
    ticket_min: float
    ticket_max: float

    @property
    def fator_servico(self) -> float:
        """Serviço anual (run-rate) por R$ 1 de principal."""
        return fator_servico_anual(self.taxa_aa, self.prazo_meses)

    def custo_anual_pct(self, aliquota_escudo: float = 0.0) -> float:
        """Custo anual por R$ 1 de principal: juros líquidos do escudo fiscal +
        tarifa proporcional diluída no prazo."""
        return self.taxa_aa * (1.0 - aliquota_escudo) + self.tarifa_pct * 12.0 / self.prazo_meses

    @property
    def custo_fixo_anual(self) -> float:
        """Tarifa fixa por contrato diluída no prazo (R$/ano)."""
        return self.tarifa_fixa * 12.0 / self.prazo_meses


@dataclass
class Solucao:
    """Resultado bruto de um backend (HiGHS, Gurobi ou heurística)."""

    status: str                    # "otimo" | "inviavel" | "limite_tempo" | "erro"
    backend: str
    x: np.ndarray                  # principal contratado por oferta (R$)
    objetivo: float = float("nan")
    tempo_s: float = 0.0
    gap: float = float("nan")
    nos: int = 0
    mensagem: str = ""
    v: Optional[np.ndarray] = None  # vetor completo de variáveis (só MILP)

    @property
    def ok(self) -> bool:
        return self.status in ("otimo", "limite_tempo") and self.x is not None


@dataclass
class Restricao:
    nome: str
    uso: float
    limite: float
    folga: float
    ativa: bool


@dataclass
class Recomendacao:
    empresa: Empresa
    perfil: PerfilRisco
    cenario: Cenario
    porte: "Porte"
    status: str                    # "ok" | "sem_credito" | "reestruturar"
    mensagem: str
    ofertas: list = field(default_factory=list)
    plano: list = field(default_factory=list)   # [(Oferta, valor_R$)]
    novo_credito: float = 0.0
    capacidade_maxima: float = 0.0
    metricas_atual: dict = field(default_factory=dict)
    metricas_ideal: dict = field(default_factory=dict)
    metricas_maximo: dict = field(default_factory=dict)
    ganho_liquido: float = 0.0
    restricoes: list = field(default_factory=list)
    precos_sombra: dict = field(default_factory=dict)
    solucao: Optional[Solucao] = None
    solucao_capacidade: Optional[Solucao] = None
    avisos: list = field(default_factory=list)


@dataclass(frozen=True)
class Porte:
    legal: str            # MEI | ME | EPP | Acima de EPP  (por faturamento)
    sebrae: str           # Micro | Pequena | Média/Grande (por funcionários)
    consistente: bool
    alerta: str
    dentro_do_escopo: bool

    @property
    def chave_parametros(self) -> str:
        return self.legal
