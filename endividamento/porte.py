"""Classificação de porte empresarial (módulo 1 do algoritmo)."""

from __future__ import annotations

from . import config
from .modelos import Porte


def classificar_porte(faturamento_anual: float, funcionarios: int, setor: str) -> Porte:
    """Classifica pela receita (critério legal, usado pelo modelo) e também pelo
    número de funcionários (critério SEBRAE), sinalizando divergências."""
    if faturamento_anual <= config.LIMITE_MEI:
        legal = "MEI"
    elif faturamento_anual <= config.LIMITE_ME:
        legal = "ME"
    elif faturamento_anual <= config.LIMITE_EPP:
        legal = "EPP"
    else:
        legal = "Acima de EPP"

    lim = config.LIMITES_SEBRAE[config.SETORES[setor]["grupo"]]
    if funcionarios <= lim["micro"]:
        sebrae = "Micro"
    elif funcionarios <= lim["pequena"]:
        sebrae = "Pequena"
    else:
        sebrae = "Média/Grande"

    esperado = {"MEI": "Micro", "ME": "Micro", "EPP": "Pequena"}.get(legal)
    consistente = esperado is None or esperado == sebrae
    alerta = ""
    if legal == "Acima de EPP":
        alerta = ("Faturamento acima do teto de EPP: fora do escopo do projeto "
                  "(ME/EPP). Os resultados são apenas indicativos.")
    elif not consistente:
        alerta = (f"Porte legal ({legal}) e critério SEBRAE ({sebrae}) divergem; "
                  "o modelo usa o porte legal (faturamento).")

    return Porte(legal=legal, sebrae=sebrae, consistente=consistente,
                 alerta=alerta, dentro_do_escopo=legal != "Acima de EPP")
