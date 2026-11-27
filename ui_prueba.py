"""
Prueba visual NO permanente: quitar emojis decorativos.
Envuelve los textos que Streamlit pinta y, solo en la sesion que tiene activado el interruptor,
elimina los emojis decorativos. Se conservan los que dan informacion (semaforos, palomita, alerta, tache).
Para quitar la prueba: borrar este archivo y las 3 lineas que lo usan en score_app.py.
"""
from __future__ import annotations

import functools
import re

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

FLAG = "_sin_emojis"
CONSERVAR = set("🟢🟡🟠🔴⚪✅⚠❌")
_EMOJI = re.compile("([\U0001F000-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2139\u2B00-\u2BFF])[\uFE0F\u200D]* ?")


def limpiar(s: str) -> str:
    """Quita cada emoji decorativo junto con el espacio que lo seguia; conserva los informativos."""
    return _EMOJI.sub(lambda m: m.group(0) if m.group(1) in CONSERVAR else "", s)


def _activo() -> bool:
    try:
        return bool(st.session_state.get(FLAG, False))
    except Exception:
        return False


def _conv(x):
    if isinstance(x, str):
        return limpiar(x)
    if isinstance(x, (list, tuple)) and x and all(isinstance(i, str) for i in x):
        return type(x)(limpiar(i) for i in x)
    return x


def _wrap(fn):
    if getattr(fn, "_sin_emojis", False):
        return fn

    @functools.wraps(fn)
    def w(*a, **k):
        if _activo():
            a = tuple(_conv(x) for x in a)
            k = {kk: (_conv(v) if kk in ("body", "label", "value", "delta", "tabs", "help") else v) for kk, v in k.items()}
        return fn(*a, **k)
    w._sin_emojis = True
    return w


METODOS = ["markdown", "caption", "subheader", "header", "title", "info", "success", "warning", "error",
           "metric", "button", "tabs", "expander", "write", "text_input", "radio", "selectbox", "slider",
           "toggle", "text_area", "spinner"]


def instalar():
    for m in METODOS:
        if hasattr(DeltaGenerator, m):
            setattr(DeltaGenerator, m, _wrap(getattr(DeltaGenerator, m)))
        if hasattr(st, m):
            setattr(st, m, _wrap(getattr(st, m)))
