"""Visualizações (matplotlib) — informações visuais do protótipo.

Decisões de design (seguem um método de dataviz com paleta validada por script):
  * azul = destaque (o resultado recomendado); laranja = risco; cinza = contexto;
  * marcas finas, grade de 1 px recessiva, sem bordas decorativas;
  * legenda sempre presente com 2+ séries; rótulos diretos só onde importam;
  * texto nunca usa a cor da série (usa tinta primária/secundária);
  * mapa de calor sequencial de um só matiz (azul claro -> escuro).
As funções devolvem `matplotlib.figure.Figure`: servem tanto ao relatório (PNG)
quanto ao Streamlit (`st.pyplot`). O backend do matplotlib é escolhido por quem chama.
"""

from __future__ import annotations

import contextlib

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .recomendador import PARAMETROS_SENSIBILIDADE
from .simulacao import resumo_risco, simular_icsd

# --- paleta (valores do tema de referência; slots 1-3 validados all-pairs) -----------
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
MUDO = "#898781"
GRADE = "#e1e0d9"
EIXO = "#c3c2b7"
AZUL = "#2a78d6"
LARANJA = "#eb6834"
AZUL_CLARO = "#86b6ef"
STATUS = {"ok": "#0ca30c", "sem_credito": "#898781", "reestruturar": "#d03b3b"}
STATUS_ROTULO = {"ok": "● Há espaço para crédito", "sem_credito": "● Sem vantagem em captar",
                 "reestruturar": "▲ Reestruturar antes de captar"}

# rampa sequencial azul (passos 100 -> 700)
_RAMPA = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("azul_seq", _RAMPA)

_ESTILO = {
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
    "axes.edgecolor": EIXO, "axes.labelcolor": TINTA_2, "axes.linewidth": 0.8,
    "xtick.color": MUDO, "ytick.color": MUDO, "text.color": TINTA,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": TINTA, "axes.titlelocation": "left", "legend.frameon": False,
    "legend.fontsize": 9, "text.parse_math": False, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
}


@contextlib.contextmanager
def _estilo():
    with mpl.rc_context(_ESTILO):
        yield


def fmt_reais(v: float) -> str:
    """R$ compacto em pt-BR: 'R$ 34 mil', 'R$ 1,2 mi'."""
    a = abs(v)
    if a >= 1e6:
        s = f"R$ {v / 1e6:.1f} mi"
    elif a >= 1e3:
        s = f"R$ {v / 1e3:.0f} mil"
    else:
        s = f"R$ {v:.0f}"
    return s.replace(".", ",")


def _pct(v: float, casas: int = 0) -> str:
    return f"{v * 100:.{casas}f}%".replace(".", ",")


def _num(v: float, casas: int = 2) -> str:
    """Número com vírgula decimal (pt-BR)."""
    return f"{v:.{casas}f}".replace(".", ",")


def _folga_vertical(ax, n_itens: int, minimo: int = 4):
    """Barras horizontais finas: com poucos itens, reserva espaço para a barra não encher o painel."""
    extra = max(0, minimo - n_itens) / 2.0
    ax.set_ylim(-0.5 - extra, n_itens - 0.5 + extra)


def _grade_h(ax):
    ax.grid(axis="y", color=GRADE, linewidth=0.7)
    ax.set_axisbelow(True)


def _grade_v(ax):
    ax.grid(axis="x", color=GRADE, linewidth=0.7)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Painéis individuais (recebem um eixo)
# ---------------------------------------------------------------------------
def painel_dividas(ax, rec):
    """Dívida total como % do faturamento: hoje x ideal x limite da política."""
    linhas = [("Hoje", rec.metricas_atual, MUDO)]
    if rec.status != "reestruturar":
        linhas.append(("Ideal", rec.metricas_ideal, AZUL))
        if rec.metricas_maximo:
            linhas.append(("Limite da política", rec.metricas_maximo, AZUL_CLARO))
    ys = np.arange(len(linhas))[::-1]
    vmax = max(m["div_faturamento"] for _, m, _ in linhas)
    for y, (rotulo, m, cor) in zip(ys, linhas):
        v = m["div_faturamento"]
        ax.barh(y, v * 100, height=0.42, color=cor)
        ax.text(v * 100 + vmax * 100 * 0.02, y,
                f"{_pct(v, 1)} do fat. · {_num(m['div_ebitda'], 1)}× EBITDA",
                va="center", fontsize=9, color=TINTA_2)
    ax.set_yticks(ys)
    ax.set_yticklabels([r for r, _, _ in linhas], color=TINTA_2)
    _folga_vertical(ax, len(linhas))
    ax.set_xlim(0, vmax * 100 * 1.55 if vmax > 0 else 1)
    ax.set_xlabel("Dívida total (% do faturamento anual)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_title("Dívida total: hoje × ideal × limite da política")
    _grade_v(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def painel_composicao(ax, rec):
    """Como o novo crédito se distribui entre as ofertas."""
    ax.set_title("Composição do novo crédito recomendado")
    if rec.status == "reestruturar":
        ax.axis("off")
        ax.text(0.0, 0.92, "▲ Reestruturar antes de captar", fontsize=11, fontweight="bold",
                color=STATUS["reestruturar"], va="top", transform=ax.transAxes)
        red = rec.metricas_atual.get("reducao_servico_necessaria", 0.0)
        ax.text(0.0, 0.76, f"Reduzir o serviço da dívida em ~{fmt_reais(red)}/ano\n"
                "(renegociação, alongamento ou amortização).", fontsize=10, color=TINTA_2,
                va="top", transform=ax.transAxes)
        return
    if not rec.plano:
        ax.axis("off")
        ax.text(0.0, 0.92, "● Não contratar novo crédito agora", fontsize=11,
                fontweight="bold", color=TINTA, va="top", transform=ax.transAxes)
        ax.text(0.0, 0.76, "O custo do crédito e o risco adicional superam\n"
                "o retorno esperado do capital.", fontsize=10, color=TINTA_2, va="top",
                transform=ax.transAxes)
        return
    ys = np.arange(len(rec.plano))[::-1]
    vmax = max(v for _, v in rec.plano)
    for y, (o, v) in zip(ys, rec.plano):
        ax.barh(y, v, height=0.42, color=AZUL)
        ax.text(v + vmax * 0.02, y, fmt_reais(v), va="center", fontsize=9, color=TINTA_2)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{o.modalidade}\n{o.prazo_meses} meses · {_pct(o.taxa_aa, 1)} a.a."
                        for o, _ in rec.plano], fontsize=8.5, color=TINTA_2)
    _folga_vertical(ax, len(rec.plano))
    ax.set_xlim(0, vmax * 1.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e3:.0f} mil")
    ax.set_xlabel("Principal contratado (R$)")
    _grade_v(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def painel_tradeoff(ax, rec, curva):
    """Curva do trade-off: retorno do crédito x perda esperada por insolvência."""
    ax.set_title("Trade-off: retorno do crédito × risco de insolvência")
    if curva is None or len(curva) < 2:
        ax.axis("off")
        ax.text(0.0, 0.9, "Sem curva (sem espaço de crédito).", color=TINTA_2,
                transform=ax.transAxes)
        return
    x = curva["credito"] / 1e3
    ax.plot(x, curva["retorno_liquido"] / 1e3, color=MUDO, linewidth=2,
            label="Retorno líquido do crédito")
    ax.plot(x, curva["perda_incremental"] / 1e3, color=LARANJA, linewidth=2,
            label="Perda esperada por insolvência")
    ax.plot(x, curva["ganho"] / 1e3, color=AZUL, linewidth=2, label="Ganho líquido")
    ideal = rec.novo_credito / 1e3
    if rec.status == "ok":
        ganho_ideal = rec.ganho_liquido / 1e3
        ax.axvline(ideal, color=TINTA_2, linewidth=0.8)
        ax.plot([ideal], [ganho_ideal], marker="o", markersize=9, linestyle="none",
                markerfacecolor=AZUL, markeredgecolor=SUPERFICIE, markeredgewidth=2, zorder=5)
        ax.text(ideal, 1.0, f" ideal: {fmt_reais(rec.novo_credito)}", fontsize=9, color=TINTA,
                va="top", transform=ax.get_xaxis_transform())
    ax.axhline(0, color=EIXO, linewidth=0.8)
    ax.set_xlabel("Novo crédito (R$ mil)")
    ax.set_ylabel("R$ mil por ano")
    ax.legend(loc="lower left")
    _grade_h(ax)


def painel_risco(ax, rec, n_sim: int = 5000):
    """Distribuição simulada do ICSD sob incerteza no EBITDA."""
    ax.set_title("Folga de caixa simulada (ICSD) com EBITDA incerto")
    series = [("Hoje", rec.metricas_atual, MUDO)]
    if rec.status != "reestruturar":
        if rec.plano:                       # sem crédito novo, "ideal" == "hoje": não duplicar a série
            series.append(("Com o crédito ideal", rec.metricas_ideal, AZUL))
        if rec.metricas_maximo:
            series.append(("No limite da política", rec.metricas_maximo, LARANJA))
    sims = [(r, simular_icsd(rec.empresa, m["servico_total"], n_sim), c) for r, m, c in series]
    topo = 8.0
    bins = np.linspace(0, topo, 65)
    for rotulo, sim, cor in sims:
        if not np.isfinite(sim).any():
            continue
        p1 = float(np.mean(sim < 1.0))
        dens, _ = np.histogram(np.clip(sim, 0, topo), bins=bins, density=True)
        ax.stairs(dens, bins, color=cor, linewidth=2, label=f"{rotulo} (P[ICSD<1] = {_pct(p1, 1)})")
        ax.stairs(dens, bins, color=cor, fill=True, alpha=0.10, linewidth=0)
    ax.axvline(1.0, color=TINTA, linewidth=0.9, label="ICSD = 1 (sem folga)")
    ax.axvline(rec.perfil.icsd_min, color=MUDO, linewidth=1.2,
               label=f"Mínimo do perfil ({_num(rec.perfil.icsd_min)})")
    ax.set_xlim(0, topo)
    ax.set_xlabel("ICSD = EBITDA / serviço da dívida")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right")


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def _tile(fig, x, y, valor, rotulo):
    fig.text(x, y, valor, fontsize=20, fontweight="bold", color=TINTA, va="bottom")
    fig.text(x, y - 0.012, rotulo, fontsize=9, color=TINTA_2, va="top")


def fig_painel(rec, curva=None) -> Figure:
    """Painel completo de uma empresa: KPIs + 4 gráficos."""
    with _estilo():
        fig = plt.figure(figsize=(13, 9.2))
        gs = fig.add_gridspec(2, 2, left=0.125, right=0.97, top=0.76, bottom=0.07,
                              hspace=0.42, wspace=0.42)
        e, m = rec.empresa, rec.metricas_ideal
        fig.text(0.04, 0.965, e.nome, fontsize=16, fontweight="bold", color=TINTA, va="top")
        fig.text(0.04, 0.935, f"{rec.porte.legal} · {e.setor} · faturamento {fmt_reais(e.faturamento_anual)}"
                 f" · EBITDA {fmt_reais(e.ebitda)} · perfil {rec.perfil.nome}"
                 "  |  DADOS FICTÍCIOS", fontsize=9.5, color=TINTA_2, va="top")
        fig.text(0.04, 0.905, STATUS_ROTULO[rec.status], fontsize=11, fontweight="bold",
                 color=STATUS[rec.status], va="top")

        if rec.status == "reestruturar":
            a = rec.metricas_atual
            tiles = [(fmt_reais(e.divida_atual), "Dívida atual"),
                     (_num(a['icsd_base']), f"ICSD atual (mín. {_num(rec.perfil.icsd_min)})"),
                     (f"{_num(a['div_ebitda'], 1)}×", "Dívida / EBITDA atual"),
                     (fmt_reais(a.get("reducao_servico_necessaria", 0)) + "/ano",
                      "Redução necessária do serviço")]
        else:
            tiles = [(fmt_reais(rec.novo_credito), "Novo crédito recomendado"),
                     (_pct(m["div_faturamento"], 1), "Dívida total ideal (% do faturamento)"),
                     (_num(m['icsd_base']), f"ICSD resultante (mín. {_num(rec.perfil.icsd_min)})"),
                     (fmt_reais(rec.ganho_liquido) + "/ano", "Ganho líquido esperado")]
        for i, (v, r) in enumerate(tiles):
            _tile(fig, 0.04 + i * 0.245, 0.835, v, r)

        painel_dividas(fig.add_subplot(gs[0, 0]), rec)
        painel_composicao(fig.add_subplot(gs[0, 1]), rec)
        painel_tradeoff(fig.add_subplot(gs[1, 0]), rec, curva)
        if rec.status == "reestruturar":
            ax = fig.add_subplot(gs[1, 1])
            painel_risco(ax, rec)
        else:
            painel_risco(fig.add_subplot(gs[1, 1]), rec)
        return fig


def _rotulo_param(nome, v):
    if nome in ("margem_ebitda", "selic_aa", "choque_ebitda"):
        return _pct(v, 0 if nome != "selic_aa" else 1)
    if nome == "icsd_min":
        return f"{v:.2f}".replace(".", ",") + "×"
    return fmt_reais(v)


def fig_sensibilidade(grade, xs, ys, nome_x, nome_y, ponto_atual=None) -> Figure:
    """Mapa de calor: crédito ideal (R$ mil) para dois parâmetros variando."""
    with _estilo():
        fig, ax = plt.subplots(figsize=(8.6, 6.0))
        dados = np.ma.masked_invalid(grade / 1e3)
        cmap = CMAP_SEQ.with_extremes(bad="#ebeae4")
        dx = (xs[1] - xs[0]) / 2
        dy = (ys[1] - ys[0]) / 2
        im = ax.imshow(dados, origin="lower", aspect="auto", cmap=cmap,
                       extent=[xs[0] - dx, xs[-1] + dx, ys[0] - dy, ys[-1] + dy])
        ax.set_xticks(xs)
        ax.set_xticklabels([_rotulo_param(nome_x, v) for v in xs], fontsize=8.5)
        ax.set_yticks(ys)
        ax.set_yticklabels([_rotulo_param(nome_y, v) for v in ys], fontsize=8.5)
        ax.set_xlabel(PARAMETROS_SENSIBILIDADE[nome_x][1])
        ax.set_ylabel(PARAMETROS_SENSIBILIDADE[nome_y][1])
        ax.set_title("Sensibilidade: novo crédito ideal (R$ mil)")
        for s in ax.spines.values():
            s.set_visible(False)
        vmax = float(dados.max()) if dados.count() else 1.0
        for j in range(len(ys)):
            for i in range(len(xs)):
                v = dados[j, i]
                if np.ma.is_masked(v):
                    ax.text(xs[i], ys[j], "—", ha="center", va="center", fontsize=9, color=TINTA_2)
                else:
                    ax.text(xs[i], ys[j], f"{v:.0f}", ha="center", va="center", fontsize=9,
                            color="#ffffff" if v > 0.5 * vmax else TINTA)
        if ponto_atual is not None:
            ax.plot([ponto_atual[0]], [ponto_atual[1]], marker="o", markersize=10,
                    linestyle="none", markerfacecolor="none", markeredgecolor=TINTA,
                    markeredgewidth=2)
            ax.annotate("cenário atual", ponto_atual, xytext=(10, 10), textcoords="offset points",
                        fontsize=9, color=TINTA,
                        bbox=dict(boxstyle="round,pad=0.25", fc=SUPERFICIE, ec="none", alpha=0.9))
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.outline.set_visible(False)
        cb.set_label("Novo crédito ideal (R$ mil)", color=TINTA_2)
        if np.isnan(grade).any():
            fig.text(0.02, 0.01, "Cinza claro = a empresa já viola a política (reestruturar).",
                     fontsize=8.5, color=TINTA_2)
        fig.tight_layout()
        return fig


def fig_carteira(recs) -> Figure:
    """Visão da carteira sintética: status por setor e crédito ideal por setor."""
    with _estilo():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(wspace=0.55))
        fig.subplots_adjust(left=0.17, right=0.98, bottom=0.22, top=0.86)
        setores = sorted({r.empresa.setor for r in recs})
        # (a) status por setor — barras empilhadas, 3 séries
        cats = [("ok", "Há espaço para crédito", AZUL), ("sem_credito", "Sem vantagem em captar", MUDO),
                ("reestruturar", "Reestruturar", LARANJA)]
        ys = np.arange(len(setores))[::-1]
        esq = np.zeros(len(setores))
        tot = np.array([sum(1 for r in recs if r.empresa.setor == s) for s in setores], float)
        for chave, rotulo, cor in cats:
            frac = np.array([sum(1 for r in recs if r.empresa.setor == s and r.status == chave)
                             for s in setores]) / np.maximum(tot, 1)
            a1.barh(ys, frac * 100, left=esq * 100, height=0.55, color=cor, label=rotulo,
                    edgecolor=SUPERFICIE, linewidth=1.5)
            esq += frac
        a1.set_yticks(ys)
        a1.set_yticklabels([f"{s} (n={int(t)})" for s, t in zip(setores, tot)], color=TINTA_2)
        a1.set_xlim(0, 100)
        a1.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        a1.set_xlabel("Participação das empresas do setor")
        a1.set_title("Situação das empresas por setor")
        a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.5)
        a1.spines["left"].set_visible(False)
        a1.tick_params(axis="y", length=0)

        # (b) crédito ideal (% do faturamento) por setor, só quem pode captar
        rng = np.random.default_rng(1)
        for yi, s in zip(ys, setores):
            v = np.array([r.novo_credito / r.empresa.faturamento_anual * 100 for r in recs
                          if r.empresa.setor == s and r.status == "ok"])
            if len(v) == 0:
                continue
            a2.plot(v, yi + rng.uniform(-0.18, 0.18, len(v)), linestyle="none", marker="o",
                    markersize=6, markerfacecolor=AZUL, markeredgecolor=SUPERFICIE,
                    markeredgewidth=1.2, alpha=0.85)
            a2.plot([np.median(v)] * 2, [yi - 0.3, yi + 0.3], color=TINTA, linewidth=2)
        a2.set_yticks(ys)
        a2.set_yticklabels(setores, color=TINTA_2)
        a2.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        a2.set_xlabel("Novo crédito ideal (% do faturamento)")
        a2.set_title("Crédito ideal por setor (traço = mediana)")
        _grade_v(a2)
        a2.spines["left"].set_visible(False)
        a2.tick_params(axis="y", length=0)
        fig.suptitle("Carteira sintética (dados fictícios)", x=0.01, ha="left", fontsize=13,
                     fontweight="bold", y=0.98)
        return fig


def fig_benchmark(df_qualidade, df_escala) -> Figure:
    """(a) ganho do guloso x ganho do MILP por empresa; (b) tempo x tamanho do catálogo."""
    with _estilo():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(wspace=0.3))
        d = df_qualidade[df_qualidade["ganho_milp"] > 0]
        lim = max(d["ganho_milp"].max(), d["ganho_guloso"].max()) * 1.05 / 1e3
        a1.plot([0, lim], [0, lim], color=TINTA_2, linewidth=0.9)
        a1.plot(d["ganho_milp"] / 1e3, d["ganho_guloso"] / 1e3, linestyle="none", marker="o",
                markersize=7, markerfacecolor=AZUL, markeredgecolor=SUPERFICIE,
                markeredgewidth=1.5, alpha=0.9)
        a1.set_xlim(0, lim)
        a1.set_ylim(0, lim)
        a1.set_xlabel("Ganho líquido anual — MILP (R$ mil)")
        a1.set_ylabel("Ganho líquido anual — guloso (R$ mil)")
        a1.set_title("Qualidade: guloso × solver (abaixo da linha = guloso pior)")
        a1.text(lim * 0.97, lim * 0.93, "guloso = MILP", ha="right", fontsize=8.5, color=TINTA_2)
        _grade_h(a1)

        cores = {"highs": AZUL, "gurobi": LARANJA, "guloso": MUDO}
        nomes = {"highs": "MILP (HiGHS)", "gurobi": "MILP (Gurobi)", "guloso": "Guloso"}
        for chave in [k for k in ("highs", "gurobi", "guloso") if k in df_escala.columns]:
            serie = df_escala[["n_ofertas", chave]].dropna()
            a2.plot(serie["n_ofertas"], serie[chave] * 1e3, color=cores[chave], linewidth=2,
                    marker="o", markersize=8, markerfacecolor=cores[chave],
                    markeredgecolor=SUPERFICIE, markeredgewidth=2, label=nomes[chave])
        a2.set_xscale("log")
        a2.set_yscale("log")
        a2.set_xlabel("Número de ofertas no catálogo")
        a2.set_ylabel("Tempo de resolução (ms)")
        a2.set_title("Escala: tempo × tamanho do problema")
        a2.legend(loc="upper left")
        _grade_h(a2)
        return fig
