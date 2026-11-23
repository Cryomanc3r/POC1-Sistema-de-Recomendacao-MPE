"""Protótipo POC I — Recomendação de estrutura de capital para MPEs."""

from .dados_ficticios import EMPRESAS_FANTASIA, gerar_carteira
from .modelos import Cenario, Empresa, Oferta, PerfilRisco, Recomendacao
from .recomendador import curva_tradeoff, grade_sensibilidade, recomendar

__all__ = ["Empresa", "PerfilRisco", "Cenario", "Oferta", "Recomendacao", "recomendar",
           "curva_tradeoff", "grade_sensibilidade",
           "EMPRESAS_FANTASIA", "gerar_carteira"]
