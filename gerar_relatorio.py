"""Gera os gráficos do protótipo (PNG) e um relatório HTML autocontido com as empresas fictícias.

Uso (na raiz do projeto):
    python gerar_relatorio.py
    python gerar_relatorio.py --perfil Conservador --selic 0.12 --saida saidas
    python gerar_relatorio.py --carteira 300 --semente 11

Parâmetros ajustáveis: perfil de risco, Selic, backend e tamanho da carteira (aqui na linha de
comando); todo o resto está em `endividamento/config.py` e nos dataclasses de `modelos.py`.
Tudo usa DADOS FICTÍCIOS.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import unicodedata
from dataclasses import replace
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from endividamento import (EMPRESAS_FANTASIA, Cenario, PerfilRisco, curva_tradeoff,  # noqa: E402
                           gerar_carteira, grade_sensibilidade, gurobi_disponivel, recomendar)
from endividamento import visualizacao as vz  # noqa: E402


def _slug(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return "".join(c if c.isalnum() else "_" for c in t.lower()).strip("_")


def _png_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    return base64.b64encode(buf.getvalue()).decode()


def _salvar(fig, caminho: Path, dpi: int = 150) -> str:
    fig.savefig(caminho, dpi=dpi)
    b64 = _png_b64(fig)
    plt.close(fig)
    return b64


CSS = """
:root{--sup:#fcfcfb;--plano:#f9f9f7;--tinta:#0b0b0b;--tinta2:#52514e;--grade:#e1e0d9;--azul:#2a78d6}
@media (prefers-color-scheme: dark){:root{--sup:#1a1a19;--plano:#0d0d0d;--tinta:#f0efec;--tinta2:#c3c2b7;--grade:#2c2c2a}}
body{margin:0;background:var(--plano);color:var(--tinta);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:36px 0 8px} p.sub{color:var(--tinta2);margin:0 0 16px}
.aviso{border:1px solid var(--grade);background:var(--sup);padding:10px 14px;border-radius:8px;color:var(--tinta2)}
table{border-collapse:collapse;width:100%;background:var(--sup);font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid var(--grade);text-align:left}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
figure{margin:12px 0;background:var(--sup);border:1px solid var(--grade);border-radius:10px;padding:8px}
figure img{width:100%;height:auto;display:block} figcaption{color:var(--tinta2);font-size:13px;padding:4px 8px}
.msg{color:var(--tinta2);margin:4px 0 0}
"""


def _tabela_resumo(recs) -> str:
    linhas = []
    for r in recs:
        e, m = r.empresa, r.metricas_ideal
        ok = r.status == "ok"
        linhas.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td class=n>{}</td><td class=n>{}</td><td class=n>{}</td>"
            "<td class=n>{}</td><td class=n>{}</td></tr>".format(
                html.escape(e.nome), html.escape(r.porte.legal), html.escape(vz.STATUS_ROTULO[r.status][2:]),
                html.escape(vz.fmt_reais(e.faturamento_anual)),
                html.escape(vz.fmt_reais(r.novo_credito) if ok else "—"),
                html.escape(vz._pct(m["div_faturamento"], 1) if ok else "—"),
                html.escape(f"{m['icsd_base']:.2f}".replace(".", ",") if ok else "—"),
                html.escape(vz.fmt_reais(r.ganho_liquido) + "/ano" if ok else "—")))
    cab = ("<tr><th>Empresa (fictícia)</th><th>Porte</th><th>Situação</th><th class=n>Faturamento</th>"
           "<th class=n>Novo crédito</th><th class=n>Dívida total ideal</th><th class=n>ICSD</th>"
           "<th class=n>Ganho líquido</th></tr>")
    return f"<table>{cab}{''.join(linhas)}</table>"


def gerar(perfil_nome: str, selic: float | None, backend: str, n_carteira: int, semente: int,
          saida: Path) -> Path:
    saida.mkdir(parents=True, exist_ok=True)
    perfil = PerfilRisco.padrao(perfil_nome)
    cen = Cenario() if selic is None else replace(Cenario(), selic_aa=selic)

    secoes, recs, imagens = [], [], {}
    for e in EMPRESAS_FANTASIA:
        r = recomendar(e, perfil, cen, backend=backend)
        recs.append(r)
        curva = None
        if r.status != "reestruturar" and r.capacidade_maxima > 0:
            curva = curva_tradeoff(e, perfil, cen, r.ofertas, r.capacidade_maxima, 41)
        imagens[e.nome] = _salvar(vz.fig_painel(r, curva), saida / f"painel_{_slug(e.nome)}.png")
        print(f"  {e.nome:36s} {r.status}")

    # sensibilidade da empresa com mais espaço de crédito
    alvo = max((r for r in recs if r.status == "ok"), key=lambda r: r.capacidade_maxima)
    e = alvo.empresa
    xs = np.round(np.linspace(0.0, 3.0 * max(e.divida_atual, 50_000.0), 6), -3)
    ys = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    g1 = grade_sensibilidade(e, perfil, cen, "divida_atual", xs, "choque_ebitda", ys, backend=backend)
    s1 = _salvar(vz.fig_sensibilidade(g1, xs, ys, "divida_atual", "choque_ebitda",
                                      (e.divida_atual, perfil.choque_ebitda)),
                 saida / "sensibilidade_divida_choque.png")
    xs2 = np.array([0.08, 0.10, 0.12, 0.14, 0.16, 0.18])
    ys2 = np.round(e.margem_ebitda * np.array([0.6, 0.8, 1.0, 1.2, 1.4]), 4)
    g2 = grade_sensibilidade(e, perfil, cen, "selic_aa", xs2, "margem_ebitda", ys2, backend=backend)
    s2 = _salvar(vz.fig_sensibilidade(g2, xs2, ys2, "selic_aa", "margem_ebitda",
                                      (cen.selic_aa, e.margem_ebitda)),
                 saida / "sensibilidade_selic_margem.png")

    carteira = [recomendar(x, perfil, cen, backend=backend, completo=False)
                for x in gerar_carteira(n_carteira, seed=semente)]
    c_b64 = _salvar(vz.fig_carteira(carteira), saida / "carteira.png")

    bench = saida / "benchmark.png"
    b_b64 = base64.b64encode(bench.read_bytes()).decode() if bench.exists() else None

    def fig(b64, legenda):
        return f'<figure><img alt="{html.escape(legenda)}" src="data:image/png;base64,{b64}"><figcaption>{html.escape(legenda)}</figcaption></figure>'

    corpo = [f"<h1>Protótipo POC I — endividamento ideal de MPEs</h1>",
             f'<p class="sub">Gerado em {date.today():%d/%m/%Y} · perfil {html.escape(perfil.nome)} · '
             f'Selic {cen.selic_aa:.1%} · solver: {html.escape(backend)}</p>'.replace(".", ","),
             '<p class="aviso"><b>Dados fictícios.</b> As empresas não existem e os parâmetros de '
             '<code>config.py</code> são placeholders ilustrativos, não dados empíricos. Os resultados '
             'demonstram o funcionamento do algoritmo, não recomendações reais de crédito.</p>',
             "<h2>Resumo</h2>", _tabela_resumo(recs), "<h2>Painel por empresa</h2>"]
    for r in recs:
        corpo.append(f'<p class="msg"><b>{html.escape(r.empresa.nome)}:</b> {html.escape(r.mensagem)}</p>')
        for a in r.avisos:
            corpo.append(f'<p class="msg">⚠ {html.escape(a)}</p>')
        corpo.append(fig(imagens[r.empresa.nome], f"Painel — {r.empresa.nome}"))
    corpo += [f"<h2>Sensibilidade — {html.escape(e.nome)}</h2>",
              fig(s1, "Crédito ideal × dívida atual e choque no EBITDA"),
              fig(s2, "Crédito ideal × Selic e margem EBITDA"),
              f"<h2>Carteira sintética ({n_carteira} empresas)</h2>",
              fig(c_b64, "Situação e crédito ideal por setor")]
    if b_b64:
        corpo += ["<h2>Solver × heurística × fórmula fechada</h2>",
                  fig(b_b64, "Resultado do benchmark (benchmarks/comparar_abordagens.py)")]

    destino = saida / "relatorio.html"
    destino.write_text(
        f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Protótipo POC I</title><style>{CSS}</style></head><body><main>"
        + "\n".join(corpo) + "</main></body></html>", encoding="utf-8")
    return destino


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perfil", default="Moderado", choices=["Conservador", "Moderado", "Arrojado"])
    ap.add_argument("--selic", type=float, default=None, help="Selic a.a. em fração (ex.: 0.14)")
    ap.add_argument("--backend", default="highs",
                    choices=["highs", "guloso"] + (["gurobi"] if gurobi_disponivel() else []))
    ap.add_argument("--carteira", type=int, default=200)
    ap.add_argument("--semente", type=int, default=7)
    ap.add_argument("--saida", default=str(Path(__file__).resolve().parent / "saidas"))
    a = ap.parse_args()
    print("Gerando relatório...")
    print("OK:", gerar(a.perfil, a.selic, a.backend, a.carteira, a.semente, Path(a.saida)))
