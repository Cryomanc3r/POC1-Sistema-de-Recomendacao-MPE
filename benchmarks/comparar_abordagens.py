"""Benchmark: fórmula fechada x heurística gulosa x solver MILP (HiGHS) [x Gurobi, se houver].

Responde, com números, à pergunta "precisa de solver ou as bibliotecas Python bastam?":

  A) FÓRMULA FECHADA  - com uma única oferta, ela reproduz o solver? (corretude)
  B) QUALIDADE        - com o catálogo real (várias ofertas), quanto o guloso perde do solver?
                        O JUIZ é a função de ganho exata (`avaliar_plano`), igual para todos.
  C) ESCALA           - como o tempo de cada método cresce com o nº de ofertas do catálogo?

Uso (a partir da raiz do projeto):
    python -m benchmarks.comparar_abordagens            # ~1-3 min
    python -m benchmarks.comparar_abordagens --rapido   # versão reduzida

Saídas em saidas/: benchmark_qualidade.csv, benchmark_escala.csv, benchmark_resumo.json, benchmark.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from endividamento import (Cenario, PerfilRisco, config, gerar_carteira,  # noqa: E402
                           gurobi_disponivel)
from endividamento import visualizacao as vz  # noqa: E402
from endividamento.heuristica import resolver_guloso  # noqa: E402
from endividamento.ofertas import gerar_ofertas  # noqa: E402
from endividamento.otimizacao import (_coeficientes, avaliar_plano, construir_modelo,  # noqa: E402
                                      limites_politica, resolver_milp, verificar_restricoes, viavel)
from endividamento.porte import classificar_porte  # noqa: E402

SAIDAS = Path(__file__).resolve().parent.parent / "saidas"
CEN = Cenario()
TOL_PWL = lambda g: max(10.0, 0.01 * abs(g))  # noqa: E731  (ver tests/test_solver.py)


def _ofertas(e, catalogo=None):
    return gerar_ofertas(e, classificar_porte(e.faturamento_anual, e.funcionarios, e.setor), CEN,
                         catalogo)


def _backends():
    return ["highs"] + (["gurobi"] if gurobi_disponivel() else [])


# --------------------------------------------------------------------------- A
def bench_formula_fechada(empresas, perfil):
    """Capacidade máxima com UMA oferta: fórmula fechada x MILP."""
    dif, n = [], 0
    for e in empresas:
        if e.ebitda <= 0:
            continue
        for mod in config.MODALIDADES:
            of = _ofertas(e, [{**mod, "prazos": (mod["prazos"][-1],)}])
            if not of:
                continue
            o, coef = of[0], _coeficientes(of)
            lim = [rhs / coef[t][0] for _, t, rhs in limites_politica(e, perfil, CEN) if coef[t][0] > 0]
            if min(lim) < 0:
                continue
            esperado = min([o.ticket_max] + lim)
            esperado = esperado if esperado >= o.ticket_min else 0.0
            sol = resolver_milp(construir_modelo(e, of, perfil, CEN, "capacidade"), "highs")
            if sol.ok:
                dif.append(abs(sol.x[0] - esperado))
                n += 1
    return dict(n_casos=n, erro_abs_max_reais=float(np.max(dif)), erro_abs_mediano_reais=float(np.median(dif)))


# --------------------------------------------------------------------------- B
def bench_qualidade(empresas, perfil):
    linhas = []
    for e in empresas:
        if e.ebitda <= 0:
            continue
        of = _ofertas(e)
        if not of:
            continue
        try:
            m = construir_modelo(e, of, perfil, CEN, "ideal")
        except ValueError:
            continue
        if not viavel(verificar_restricoes(e, of, np.zeros(len(of)), perfil, CEN)):
            continue                                        # já viola a política: nada a otimizar
        sol = resolver_milp(m, "highs")
        gul = resolver_guloso(e, of, perfil, CEN)
        if not sol.ok:
            continue
        g_m = avaliar_plano(e, of, sol.x, perfil, CEN)["ganho_liquido"]
        g_g = avaliar_plano(e, of, gul.x, perfil, CEN)["ganho_liquido"]
        idx = lambda x: tuple(np.flatnonzero(x > 1e-6))  # noqa: E731
        linhas.append(dict(
            empresa=e.nome, setor=e.setor, ganho_milp=g_m, ganho_guloso=g_g,
            credito_milp=float(sol.x.sum()), credito_guloso=float(gul.x.sum()),
            mesmo_plano=idx(sol.x) == idx(gul.x), t_milp=sol.tempo_s, t_guloso=gul.tempo_s,
            guloso_viavel=viavel(verificar_restricoes(e, of, gul.x, perfil, CEN))))
    return pd.DataFrame(linhas)


def resumo_qualidade(df):
    d = df[df["ganho_milp"] > 1.0].copy()                   # onde há ganho a disputar
    perda = d["ganho_milp"] - d["ganho_guloso"]
    pior = perda > d["ganho_milp"].map(TOL_PWL)             # perda além do erro da aproximação
    return dict(
        n_empresas=int(len(df)), n_com_ganho_positivo=int(len(d)),
        guloso_sempre_viavel=bool(df["guloso_viavel"].all()),
        n_guloso_pior=int(pior.sum()),
        pct_guloso_pior=float(100 * pior.mean()) if len(d) else 0.0,
        perda_relativa_media_entre_piores_pct=float(100 * (perda[pior] / d["ganho_milp"][pior]).mean()) if pior.any() else 0.0,
        perda_relativa_max_pct=float(100 * (perda / d["ganho_milp"]).max()) if len(d) else 0.0,
        perda_agregada_pct=float(100 * perda.sum() / d["ganho_milp"].sum()) if len(d) else 0.0,
        n_mesmo_plano=int(d["mesmo_plano"].sum()),
        guloso_supera_milp_alem_da_tolerancia=int(((d["ganho_guloso"] - d["ganho_milp"])
                                                   > d["ganho_milp"].map(TOL_PWL)).sum()),
        tempo_medio_milp_ms=float(1e3 * df["t_milp"].mean()),
        tempo_medio_guloso_ms=float(1e3 * df["t_guloso"].mean()))


# --------------------------------------------------------------------------- C
def catalogo_sintetico(n_modalidades: int, seed: int = 0):
    """n_modalidades x 5 prazos = 5n ofertas, parâmetros sorteados (reprodutível)."""
    rng = np.random.default_rng(seed)
    cat = []
    for k in range(n_modalidades):
        cat.append(dict(nome=f"Linha sintética {k:02d}", prazos=(12, 24, 36, 48, 60),
                        spread=float(rng.uniform(0.04, 0.25)), premio_prazo=float(rng.uniform(0.004, 0.012)),
                        tarifa_pct=float(rng.uniform(0.005, 0.02)), tarifa_fixa=float(rng.choice([0, 300, 800])),
                        garantia_pct=float(rng.choice([0.0, 0.2, 0.5, 1.0])),
                        teto_fat=float(rng.uniform(0.10, 0.35)), ticket_min=float(rng.choice([3_000, 10_000, 20_000]))))
    return cat


def bench_escala(empresas, perfil, tamanhos_modalidades, n_empresas, tempo_limite):
    """Tempo médio por empresa x nº de ofertas. Usa empresas com ganho positivo no catálogo real."""
    base = []
    for e in empresas:
        if e.ebitda <= 0:
            continue
        of = _ofertas(e)
        if not of:
            continue
        try:
            m = construir_modelo(e, of, perfil, CEN, "ideal")
        except ValueError:
            continue
        if not viavel(verificar_restricoes(e, of, np.zeros(len(of)), perfil, CEN)):
            continue
        s = resolver_milp(m, "highs")
        if s.ok and s.x.sum() > 0 and e.faturamento_anual > 800_000:
            base.append(e)
        if len(base) >= n_empresas:
            break
    linhas = []
    for nm in tamanhos_modalidades:
        cat = catalogo_sintetico(nm)
        acum = {b: [] for b in _backends() + ["guloso"]}
        n_of, limite, gaps, ganho_rel = [], 0, [], []
        for e in base:
            of = _ofertas(e, cat)
            n_of.append(len(of))
            m = construir_modelo(e, of, perfil, CEN, "ideal")
            for b in _backends():
                s = resolver_milp(m, b, tempo_limite=tempo_limite)
                acum[b].append(s.tempo_s)
                if b == "highs":
                    limite += s.status == "limite_tempo"
                    gaps.append(s.gap)
                    g_m = avaliar_plano(e, of, s.x, perfil, CEN)["ganho_liquido"] if s.ok else np.nan
            t0 = time.perf_counter()
            gul = resolver_guloso(e, of, perfil, CEN)
            acum["guloso"].append(time.perf_counter() - t0)
            g_g = avaliar_plano(e, of, gul.x, perfil, CEN)["ganho_liquido"]
            if g_m and g_m > 1:
                ganho_rel.append(g_g / g_m)
        linha = dict(n_ofertas=int(np.round(np.mean(n_of))), n_binarias=int(np.round(np.mean(n_of))),
                     solves_no_limite_de_tempo=int(limite), gap_max=float(np.nanmax(gaps)),
                     guloso_ganho_relativo_medio=float(np.mean(ganho_rel)) if ganho_rel else np.nan)
        for b, v in acum.items():
            linha[b] = float(np.mean(v))
            linha[b + "_max"] = float(np.max(v))
        linhas.append(linha)
        print(f"   {linha['n_ofertas']:4d} ofertas: " + "  ".join(
            f"{b}={1e3 * linha[b]:8.1f} ms" for b in acum), flush=True)
    return pd.DataFrame(linhas), len(base)


# --------------------------------------------------------------------------- main
def main(rapido: bool = False):
    SAIDAS.mkdir(exist_ok=True)
    perfil = PerfilRisco.padrao("Moderado")
    carteira = gerar_carteira(60 if rapido else 200, seed=7)
    resumo = dict(gurobi_disponivel=gurobi_disponivel(), perfil=perfil.nome, n_carteira=len(carteira))

    print("A) fórmula fechada x MILP (uma oferta)")
    resumo["A_formula_fechada"] = bench_formula_fechada(carteira, perfil)
    print("  ", resumo["A_formula_fechada"])

    print("B) qualidade: guloso x MILP (catálogo real)")
    dq = bench_qualidade(carteira, perfil)
    resumo["B_qualidade"] = resumo_qualidade(dq)
    print("  ", json.dumps(resumo["B_qualidade"], ensure_ascii=False))

    print("C) escala: tempo x nº de ofertas")
    tam = [2, 4, 8, 16] if rapido else [2, 4, 8, 16, 32, 64]
    de, n_emp = bench_escala(carteira, perfil, tam, n_empresas=4 if rapido else 8,
                             tempo_limite=20.0 if rapido else 60.0)
    resumo["C_escala"] = dict(n_empresas_por_ponto=n_emp, pontos=de.to_dict(orient="records"))

    dq.to_csv(SAIDAS / "benchmark_qualidade.csv", index=False)
    de.to_csv(SAIDAS / "benchmark_escala.csv", index=False)
    (SAIDAS / "benchmark_resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False,
                                                              default=float), encoding="utf-8")
    fig = vz.fig_benchmark(dq, de)
    fig.savefig(SAIDAS / "benchmark.png", dpi=150)
    print("salvo em", SAIDAS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    main(ap.parse_args().rapido)
