# -*- coding: utf-8 -*-
"""
app.py  -  Interfaz web del Proyecto RNN (Streamlit)
----------------------------------------------------
Panel de PRONÓSTICO DE VENTAS con una Red Neuronal Recurrente (LSTM).

La interfaz NO entrena en vivo: el modelo ya fue entrenado para los 500 productos
(10 tiendas x 50 productos) y los resultados están en `resultados/cache/`. Aquí
solo se eligen la tienda y el producto, y el panel muestra al instante el
pronóstico del día siguiente, qué tan confiable es y cómo se compara la
predicción con la realidad.

Ejecutar:
    streamlit run src/app.py
"""

import os
import sys
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config

DIR_CACHE = config.DIR_RESULTADOS / "cache"

# --------------------------------------------------------------------------
st.set_page_config(page_title="Pronóstico de Ventas · IA", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

# --- Estilos (look limpio tipo dashboard de predicciones) -----------------
st.markdown("""
<style>
    .stApp { background: radial-gradient(1200px 600px at 20% -10%, #1a1f44 0%, #0b1020 55%); }
    #MainMenu, footer, header {visibility: hidden;}
    .block-container { padding-top: 1.6rem; }

    .banner {
        background: linear-gradient(120deg, #7C3AED 0%, #4f46e5 45%, #06B6D4 100%);
        padding: 22px 30px; border-radius: 20px; color: white;
        box-shadow: 0 12px 34px rgba(79,70,229,.40); margin-bottom: 8px;
    }
    .banner h1 { margin: 0; font-size: 1.85rem; letter-spacing:.2px;}
    .banner p  { margin: 6px 0 0 0; opacity: .94; font-size: 1.0rem; }

    .hero {
        background: linear-gradient(135deg,#10b981 0%,#06b6d4 50%,#6366f1 100%);
        border-radius: 22px; padding: 26px 30px; color:white;
        box-shadow: 0 14px 40px rgba(6,182,212,.35);
    }
    .hero .lbl { font-size:.95rem; opacity:.95; letter-spacing:.04em; }
    .hero .big { font-size:4.6rem; font-weight:800; line-height:1; margin:6px 0; }
    .hero .uds { font-size:1.1rem; opacity:.95; }
    .hero .delta { font-size:1.0rem; margin-top:10px; background:rgba(255,255,255,.16);
                   display:inline-block; padding:4px 12px; border-radius:30px; }

    .card {
        background: linear-gradient(150deg,#171c3a,#10142b); border-radius:18px;
        padding:18px 20px; border:1px solid rgba(124,92,234,.22);
        box-shadow:0 8px 22px rgba(0,0,0,.30); height:100%;
    }
    .card .lbl { color:#93a0c9; font-size:.78rem; text-transform:uppercase; letter-spacing:.07em;}
    .card .val { color:#ffffff; font-size:1.7rem; font-weight:700; margin-top:6px; }
    .card .sub { color:#7C5CFF; font-size:.80rem; margin-top:4px; }

    h2, h3, label, .stMarkdown, p { color:#e7eaf7 !important; }
    .stProgress > div > div > div { background-image: linear-gradient(90deg,#10b981,#06b6d4);}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cargar_df():
    return pd.read_csv(config.RUTA_DATOS, parse_dates=["date"])


@st.cache_data(show_spinner=False)
def serie_producto(tienda, producto):
    df = cargar_df()
    s = (df[(df["store"] == tienda) & (df["item"] == producto)]
         .sort_values("date").reset_index(drop=True))
    return s.rename(columns={"date": "fecha", "sales": "ventas"})[["fecha", "ventas"]]


@st.cache_data(show_spinner=False)
def cargar_cache(tienda, producto):
    ruta = DIR_CACHE / f"t{tienda}_p{producto}.json"
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def fechas_test():
    ruta = DIR_CACHE / "_fechas_test.json"
    if not ruta.exists():
        return []
    return json.loads(ruta.read_text(encoding="utf-8"))


# --- Selección (admite parámetros en la URL: ?tienda=3&producto=25) --------
def _qp_int(nombre, defecto, lo, hi):
    try:
        v = int(st.query_params.get(nombre, defecto))
        return v if lo <= v <= hi else defecto
    except (TypeError, ValueError):
        return defecto


t_def = _qp_int("tienda", 1, 1, 10)
p_def = _qp_int("producto", 1, 1, 50)

st.sidebar.markdown("### 🛒 Elige qué pronosticar")
tienda = st.sidebar.selectbox("Tienda", list(range(1, 11)), index=t_def - 1)
producto = st.sidebar.selectbox("Producto", list(range(1, 51)), index=p_def - 1)
st.sidebar.caption("El modelo de IA ya está entrenado para los 500 productos. "
                   "Elige uno y verás el pronóstico al instante.")
st.sidebar.divider()
st.sidebar.markdown(
    "**¿Cómo funciona?**\n\n"
    "Una red neuronal **LSTM** lee los últimos 30 días de ventas y la época del "
    "año, y predice cuántas unidades se venderán **mañana**.")

# Mantener la URL sincronizada con la selección (para compartir / capturar).
st.query_params["tienda"] = str(tienda)
st.query_params["producto"] = str(producto)

# --- Banner ----------------------------------------------------------------
st.markdown(f"""
<div class="banner">
  <h1>📈 Pronóstico de Ventas con Inteligencia Artificial</h1>
  <p>Red Neuronal Recurrente (LSTM) · Tienda {tienda} · Producto {producto}</p>
</div>
""", unsafe_allow_html=True)

datos = cargar_cache(tienda, producto)
serie = serie_producto(tienda, producto)

if datos is None:
    st.info("⏳ Este producto se está procesando. Vuelve en un momento o elige "
            "otro producto en la barra lateral.")
    st.stop()

# --------------------------------------------------------------------------
# HERO: el pronóstico del día siguiente
# --------------------------------------------------------------------------
pron = datos["pronostico"]
ultima = datos["ultima_venta"]
prom = datos["promedio_historico"]
diff = pron - prom
flecha = "▲" if diff >= 0 else "▼"
signo = "más" if diff >= 0 else "menos"

izq, der = st.columns([1.05, 1.35], gap="large")

with izq:
    st.markdown(f"""
    <div class="hero">
      <div class="lbl">Pronóstico para {datos['fecha_pronostico']}</div>
      <div class="big">{pron:.0f}</div>
      <div class="uds">unidades estimadas (valor exacto: {pron:.2f})</div>
      <div class="delta">{flecha} {abs(diff):.1f} uds {signo} que el promedio histórico</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption(f"Último día con datos reales: {datos['fecha_ultimo_dato']} "
               f"→ se vendieron {ultima} unidades.")

with der:
    precision = max(0.0, 100.0 - datos["metricas"]["MAPE_%"])
    st.markdown("#### ¿Qué tan confiable es?")
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="card"><div class="lbl">Precisión</div>'
                f'<div class="val">{precision:.0f}%</div>'
                f'<div class="sub">aciertos del modelo</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="card"><div class="lbl">Error típico (MAE)</div>'
                f'<div class="val">±{datos["metricas"]["MAE"]:.1f}</div>'
                f'<div class="sub">unidades de diferencia</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="card"><div class="lbl">Venta promedio</div>'
                f'<div class="val">{prom:.1f}</div>'
                f'<div class="sub">uds/día históricas</div></div>', unsafe_allow_html=True)
    st.caption("La precisión se mide sobre todo un año que el modelo nunca vio "
               "durante el entrenamiento (datos reales de 2017).")

st.write("")

# --------------------------------------------------------------------------
# GRÁFICA 1: tendencia reciente + el punto pronosticado (estilo predicción)
# --------------------------------------------------------------------------
st.markdown("#### Tendencia reciente y pronóstico de mañana")

cola = serie.tail(60)
f_pron = pd.Timestamp(datos["fecha_pronostico"])

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=cola["fecha"], y=cola["ventas"], mode="lines",
    name="Ventas reales", line=dict(color="#22d3ee", width=2.4),
    fill="tozeroy", fillcolor="rgba(34,211,238,.10)"))
# Conexión punteada del último real al pronóstico
fig.add_trace(go.Scatter(
    x=[cola["fecha"].iloc[-1], f_pron],
    y=[cola["ventas"].iloc[-1], pron],
    mode="lines", line=dict(color="#fbbf24", width=2, dash="dot"),
    showlegend=False))
# Punto pronosticado
fig.add_trace(go.Scatter(
    x=[f_pron], y=[pron], mode="markers+text",
    name="Pronóstico", marker=dict(color="#fbbf24", size=16,
                                   line=dict(color="white", width=2)),
    text=[f" {pron:.0f}"], textposition="top center",
    textfont=dict(color="#fde68a", size=14)))
fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.03)",
                  font=dict(color="#dfe3f5"),
                  legend=dict(orientation="h", y=1.12, x=0),
                  xaxis=dict(gridcolor="rgba(255,255,255,.07)"),
                  yaxis=dict(gridcolor="rgba(255,255,255,.07)", title="Unidades"))
st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# GRÁFICA 2: predicción vs realidad (todo el último año = la "prueba")
# --------------------------------------------------------------------------
st.markdown("#### Predicción vs. realidad — todo el último año de prueba")
st.caption("Cada punto del año 2017 fue pronosticado por el modelo y comparado "
           "con la venta real. Así se valida que las predicciones son confiables.")

fechas = pd.to_datetime(fechas_test())
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=fechas, y=datos["y_test_real"], mode="lines",
                          name="Real", line=dict(color="#22d3ee", width=1.6)))
fig2.add_trace(go.Scatter(x=fechas, y=datos["pred_real"], mode="lines",
                          name="Predicción IA",
                          line=dict(color="#f472b6", width=1.8, dash="dash")))
fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.03)",
                   font=dict(color="#dfe3f5"),
                   legend=dict(orientation="h", y=1.12, x=0),
                   xaxis=dict(gridcolor="rgba(255,255,255,.07)"),
                   yaxis=dict(gridcolor="rgba(255,255,255,.07)", title="Unidades"))
st.plotly_chart(fig2, width="stretch")

# --------------------------------------------------------------------------
# Detalles técnicos (plegado, para no saturar)
# --------------------------------------------------------------------------
with st.expander("🔬 Detalles técnicos del modelo"):
    m = datos["metricas"]
    a, b, c, d = st.columns(4)
    a.metric("MAE", f"{m['MAE']} uds", help="Error absoluto medio")
    b.metric("RMSE", f"{m['RMSE']} uds", help="Penaliza más los errores grandes")
    c.metric("MAPE", f"{m['MAPE_%']} %", help="Error porcentual medio")
    d.metric("Parámetros", f"{datos['total_parametros']:,}",
             help="Pesos entrenables de la red")
    st.caption(f"Entrenado en {datos['epocas_realizadas']} épocas · "
               f"ventana de {datos['ventana']} días · arquitectura LSTM de dos entradas "
               f"(secuencia + calendario).")

    if datos.get("history_loss"):
        figl = go.Figure()
        figl.add_trace(go.Scatter(y=datos["history_loss"], name="Entrenamiento",
                                  line=dict(color="#7C5CFF")))
        figl.add_trace(go.Scatter(y=datos["history_val_loss"], name="Validación",
                                  line=dict(color="#22d3ee")))
        figl.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10),
                           paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(255,255,255,.03)",
                           font=dict(color="#dfe3f5"),
                           legend=dict(orientation="h", y=1.2),
                           xaxis=dict(title="Época", gridcolor="rgba(255,255,255,.07)"),
                           yaxis=dict(gridcolor="rgba(255,255,255,.07)"))
        st.plotly_chart(figl, width="stretch")

st.caption("Universidad Veracruzana · Inteligencia Artificial Aplicada · "
           "Pronóstico de demanda con redes neuronales recurrentes (LSTM).")
