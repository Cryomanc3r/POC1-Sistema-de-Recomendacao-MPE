"""Streamlit de mentira, ESTRITO, só para executar o `app.py` em ambientes sem Streamlit.

O que isto verifica: o script roda de ponta a ponta, só chama funções `st.*` que existem (qualquer
atributo desconhecido levanta AttributeError), com os parâmetros que a API real aceita (as
assinaturas abaixo espelham as do Streamlit >= 1.30) e passa às tabelas/figuras objetos válidos.

O que NÃO verifica: o visual real da página, o comportamento de reexecução do Streamlit, nem
mudanças de API em versões futuras. Rodar `streamlit run app.py` de verdade continua necessário.
"""
from __future__ import annotations

import contextlib
import runpy
import sys
import types
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


class ParadaDoApp(Exception):
    """Equivalente de st.stop()."""


class _Contexto:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, nome):          # colunas/abas/sidebar expõem os mesmos widgets
        return getattr(self._st, nome)


class StreamlitFalso:
    def __init__(self, respostas=None, botoes=()):
        self.respostas = dict(respostas or {})
        self.botoes = set(botoes)
        self.chamadas: list[tuple[str, tuple]] = []
        self.sidebar = _Contexto(self)

    # ---- util
    def _reg(self, nome, *info):
        self.chamadas.append((nome, info))

    def _valor(self, label, padrao):
        return self.respostas.get(label, padrao)

    def chamou(self, nome, trecho=None):
        return any(n == nome and (trecho is None or any(trecho in str(i) for i in info))
                   for n, info in self.chamadas)

    # ---- configuração e texto
    def set_page_config(self, page_title=None, page_icon=None, layout="centered",
                        initial_sidebar_state="auto"):
        assert layout in ("centered", "wide")
        self._reg("set_page_config")

    def title(self, corpo): self._reg("title", corpo)
    def header(self, corpo): self._reg("header", corpo)
    def subheader(self, corpo): self._reg("subheader", corpo)
    def caption(self, corpo): self._reg("caption", corpo)
    def write(self, *args): self._reg("write", *args)
    def markdown(self, corpo, unsafe_allow_html=False): self._reg("markdown", corpo)
    def success(self, corpo): self._reg("success", corpo)
    def info(self, corpo): self._reg("info", corpo)
    def warning(self, corpo): self._reg("warning", corpo)
    def error(self, corpo): self._reg("error", corpo)

    def stop(self):
        self._reg("stop")
        raise ParadaDoApp()

    # ---- widgets de entrada
    def radio(self, label, options, index=0, key=None, help=None):
        opcoes = list(options)
        v = self._valor(label, opcoes[index])
        assert v in opcoes, (label, v)
        self._reg("radio", label)
        return v

    def selectbox(self, label, options, index=0, format_func=str, key=None, help=None):
        opcoes = list(options)
        v = self._valor(label, opcoes[index])
        assert v in opcoes, (label, v, opcoes)
        format_func(v)
        self._reg("selectbox", label)
        return v

    def slider(self, label, min_value=None, max_value=None, value=None, step=None, format=None,
               key=None, help=None):
        v = self._valor(label, value)
        assert min_value <= v <= max_value, (label, v, min_value, max_value)
        self._reg("slider", label)
        return v

    def number_input(self, label, min_value=None, max_value=None, value=0, step=None, format=None,
                     key=None, help=None):
        v = self._valor(label, value)
        assert min_value <= v <= max_value, (label, v, min_value, max_value)
        self._reg("number_input", label)
        return v

    def button(self, label, key=None, help=None):
        self._reg("button", label)
        return label in self.botoes

    # ---- layout
    def expander(self, label, expanded=False):
        self._reg("expander", label)
        return _Contexto(self)

    def tabs(self, labels):
        self._reg("tabs", tuple(labels))
        return [_Contexto(self) for _ in labels]

    def columns(self, spec, gap="small"):
        n = spec if isinstance(spec, int) else len(spec)
        assert n >= 1
        return [_Contexto(self) for _ in range(n)]

    @contextlib.contextmanager
    def spinner(self, text="In progress..."):
        self._reg("spinner", text)
        yield

    # ---- saída de dados
    def metric(self, label, value, delta=None):
        assert isinstance(label, str) and isinstance(value, str)
        self._reg("metric", label, value)

    def dataframe(self, data=None, hide_index=None):
        assert isinstance(data, pd.DataFrame) and len(data.columns) >= 2
        self._reg("dataframe", tuple(data.columns), len(data))

    def pyplot(self, fig=None, clear_figure=None):
        assert isinstance(fig, Figure)
        fig.canvas.draw()                  # força a renderização (acha erros de layout/texto)
        self._reg("pyplot", fig.get_size_inches().tolist())


def executar_app(caminho_app: Path, respostas=None, botoes=()) -> StreamlitFalso:
    """Executa o app.py com o Streamlit falso injetado em sys.modules."""
    st = StreamlitFalso(respostas, botoes)
    modulo = types.ModuleType("streamlit")
    for nome in dir(st):
        if not nome.startswith("_") and nome not in ("respostas", "botoes", "chamadas", "chamou"):
            setattr(modulo, nome, getattr(st, nome))
    anterior = sys.modules.get("streamlit")
    sys.modules["streamlit"] = modulo
    try:
        runpy.run_path(str(caminho_app), run_name="__main__")
    finally:
        if anterior is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = anterior
    return st
