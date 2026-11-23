"""Geração do catálogo de ofertas (modalidade x prazo) para uma empresa."""

from __future__ import annotations

from typing import Optional

from . import config
from .modelos import Cenario, Empresa, Oferta, Porte


def gerar_ofertas(empresa: Empresa, porte: Porte, cenario: Cenario,
                  catalogo: Optional[list] = None) -> list:
    """Cria uma Oferta por (modalidade, prazo).

    taxa_aa = Selic + spread da modalidade + prêmio de prazo + spread de porte
              (+ 2 p.p. para empresas com menos de 2 anos).

    Ofertas cujo teto (fração do faturamento) fica abaixo do ticket mínimo são
    descartadas, pois jamais poderiam ser contratadas.
    """
    catalogo = catalogo if catalogo is not None else config.MODALIDADES
    spread_porte = config.SPREAD_PORTE[porte.chave_parametros]
    ajuste_jovem = 0.02 if empresa.idade_anos < 2 else 0.0

    ofertas = []
    for mi, mod in enumerate(catalogo):
        teto = mod["teto_fat"] * empresa.faturamento_anual
        if teto < mod["ticket_min"]:
            continue
        for prazo in mod["prazos"]:
            anos_acima_12m = max(0.0, (prazo - 12) / 12.0)
            taxa = (cenario.selic_aa + mod["spread"] + mod["premio_prazo"] * anos_acima_12m
                    + spread_porte + ajuste_jovem)
            ofertas.append(Oferta(
                id=f"{mi}-{prazo}", modalidade=mod["nome"], prazo_meses=prazo,
                taxa_aa=taxa, tarifa_pct=mod["tarifa_pct"], tarifa_fixa=mod["tarifa_fixa"],
                garantia_pct=mod["garantia_pct"], ticket_min=mod["ticket_min"],
                ticket_max=teto))
    return ofertas
