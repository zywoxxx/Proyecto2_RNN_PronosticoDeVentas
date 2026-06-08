# -*- coding: utf-8 -*-
"""
generar_memoria.py
------------------
Genera la "Memoria del Proyecto" en PDF con el MISMO formato institucional de la
Universidad Veracruzana usado en Proyecto1_ML_DetectorDeSpam (portada con logo,
profesor y equipo; encabezado en cada página; secciones 2.1 a 2.4 y capturas).

A diferencia de la versión anterior, esta memoria destaca la INTERFAZ WEB de
predicciones (igual que Proyecto1 destaca su frontend) y el hecho de que el
modelo ya viene pre-entrenado para los 500 productos.

Salida: Proyecto2_RNN_PronosticoDeVentas.pdf

Uso:
    python src/generar_memoria.py
"""

import json
from pathlib import Path

from fpdf import FPDF
from PIL import Image as PILImage

import config

SALIDA = config.ROOT / "Proyecto2_RNN_PronosticoDeVentas.pdf"
LOGO = config.ROOT / "memoria_assets" / "p1_0_Image13.jpg"
DIR_CAP = config.ROOT / "capturas"
DIR_RES = config.ROOT / "resultados"
DIR_CACHE = DIR_RES / "cache"

IMG_DOCKER = "zywxx/proyecto2-rnn"
URL_DOCKER = "https://hub.docker.com/r/zywxx/proyecto2-rnn"
URL_GITHUB = "https://github.com/zywoxxx/Proyecto2_RNN_PronosticoDeVentas"
PROFESOR = "Dr. Gabriel Rodríguez Vásquez"
EQUIPO = [
    "William Tehuatle Sosa",
    "Gael Domínguez García",
    "Alejandro Pacheco Luna",
    "Luis Rodríguez Castillo",
]
TITULO_PROYECTO = ("Pronóstico de Ventas con Redes Neuronales "
                   "Recurrentes (LSTM)")

GRIS = (90, 90, 90)
NEGRO = (20, 20, 20)


# --------------------------------------------------------------------------
def resumen_cache():
    """Métricas agregadas de todos los productos pre-entrenados."""
    rj = DIR_CACHE / "_resumen.json"
    if rj.exists():
        return json.loads(rj.read_text(encoding="utf-8"))
    maes, rmses, mapes = [], [], []
    for r in DIR_CACHE.glob("t*_p*.json"):
        d = json.loads(r.read_text(encoding="utf-8"))
        maes.append(d["metricas"]["MAE"])
        rmses.append(d["metricas"]["RMSE"])
        mapes.append(d["metricas"]["MAPE_%"])
    n = max(1, len(maes))
    return {
        "combinaciones": len(maes),
        "MAE_promedio": round(sum(maes) / n, 3),
        "RMSE_promedio": round(sum(rmses) / n, 3),
        "MAPE_promedio": round(sum(mapes) / n, 2),
        "MAE_mejor": round(min(maes), 3) if maes else 0.0,
        "MAPE_mejor": round(min(mapes), 2) if mapes else 0.0,
    }


def ejemplo_cache():
    rj = DIR_CACHE / "t1_p1.json"
    if rj.exists():
        return json.loads(rj.read_text(encoding="utf-8"))
    return {"metricas": {"MAE": 0, "RMSE": 0, "MAPE_%": 0},
            "total_parametros": 0, "pronostico": 0}


# --------------------------------------------------------------------------
class Memoria(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_y(10)
        self.set_font("Sans", "", 8.5)
        self.set_text_color(*GRIS)
        self.multi_cell(
            0, 4,
            "Universidad Veracruzana  |  Facultad de Negocios y Tecnologías  |  "
            "Inteligencia Artificial Aplicada",
            align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(self.epw / 2, 4, f"Prof. {PROFESOR.replace('Dr. ', '')}")
        self.cell(self.epw / 2, 4, f"Página {self.page_no() - 1}",
                  align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(170, 170, 170)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(6)


def fuentes(pdf):
    pdf.add_font("Sans", "", r"C:\Windows\Fonts\arial.ttf")
    pdf.add_font("Sans", "B", r"C:\Windows\Fonts\arialbd.ttf")
    pdf.add_font("Sans", "I", r"C:\Windows\Fonts\ariali.ttf")
    pdf.add_font("Mono", "", r"C:\Windows\Fonts\consola.ttf")


def seccion(pdf, texto):
    pdf.ln(2)
    pdf.set_font("Sans", "B", 13)
    pdf.set_text_color(*NEGRO)
    pdf.multi_cell(0, 7, texto, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def subtitulo(pdf, texto):
    pdf.set_font("Sans", "B", 11)
    pdf.set_text_color(*NEGRO)
    pdf.multi_cell(0, 6, texto, new_x="LMARGIN", new_y="NEXT")


def parrafo(pdf, texto):
    pdf.set_font("Sans", "", 11)
    pdf.set_text_color(*NEGRO)
    pdf.multi_cell(0, 5.8, texto, align="J", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def vinetas(pdf, items):
    pdf.set_font("Sans", "", 11)
    pdf.set_text_color(*NEGRO)
    for it in items:
        pdf.cell(6, 5.8, "•")
        pdf.multi_cell(0, 5.8, it, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def lista_num(pdf, items):
    pdf.set_font("Sans", "", 11)
    pdf.set_text_color(*NEGRO)
    for i, it in enumerate(items, 1):
        pdf.cell(7, 5.8, f"{i}.")
        pdf.multi_cell(0, 5.8, it, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def codigo(pdf, texto):
    pdf.set_font("Mono", "", 9)
    pdf.set_fill_color(244, 244, 244)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 4.8, texto, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def imagen_centrada(pdf, ruta, ancho):
    ruta = Path(ruta)
    if not ruta.exists():
        pdf.set_font("Sans", "I", 9)
        pdf.set_text_color(*GRIS)
        pdf.multi_cell(0, 5, f"[imagen no disponible: {ruta.name}]",
                       align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        return
    with PILImage.open(ruta) as im:
        wpx, hpx = im.size
    disp_h = ancho * hpx / wpx
    avail = (pdf.h - pdf.b_margin) - pdf.get_y()
    if disp_h > avail:
        if pdf.get_y() > pdf.t_margin + 35:
            pdf.add_page()
            avail = (pdf.h - pdf.b_margin) - pdf.get_y()
        if disp_h > avail:
            disp_h = avail
            ancho = disp_h * wpx / hpx
    x = (pdf.w - ancho) / 2
    y = pdf.get_y()
    # marco sutil
    pdf.set_draw_color(200, 200, 200)
    pdf.rect(x, y, ancho, disp_h)
    pdf.image(str(ruta), x=x, y=y, w=ancho)
    pdf.set_y(y + disp_h + 4)


def captura(pdf, etiqueta, descripcion, ruta, ancho=165):
    if pdf.get_y() > pdf.h - 75:
        pdf.add_page()
    pdf.set_font("Sans", "B", 10.5)
    pdf.set_text_color(*NEGRO)
    pdf.multi_cell(0, 5.5, etiqueta, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(0.5)
    imagen_centrada(pdf, ruta, ancho)
    pdf.set_font("Sans", "I", 9.5)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(0, 4.8, "Descripción: " + descripcion, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)


# --------------------------------------------------------------------------
def main():
    R = resumen_cache()
    EJ = ejemplo_cache()
    em = EJ["metricas"]

    pdf = Memoria(orientation="P", unit="mm", format="Letter")
    fuentes(pdf)
    pdf.set_margins(20, 18, 20)
    pdf.set_auto_page_break(auto=True, margin=20)

    # ---------------- PORTADA ----------------
    pdf.add_page()
    pdf.ln(14)
    if LOGO.exists():
        with PILImage.open(LOGO) as im:
            wpx, hpx = im.size
        lw = 34
        pdf.image(str(LOGO), x=(pdf.w - lw) / 2, y=pdf.get_y(), w=lw)
        pdf.set_y(pdf.get_y() + lw * hpx / wpx + 8)

    def centro(txt, size, bold=False, gap=6, color=NEGRO):
        pdf.set_font("Sans", "B" if bold else "", size)
        pdf.set_text_color(*color)
        pdf.multi_cell(0, gap, txt, align="C", new_x="LMARGIN", new_y="NEXT")

    centro("Universidad Veracruzana", 16, bold=True, gap=8)
    centro("Facultad de Negocios y Tecnologías", 13, gap=7)
    centro("Experiencia Educativa: Inteligencia Artificial Aplicada", 12, gap=7)
    pdf.ln(8)
    centro("Memoria del Proyecto", 14, bold=True, gap=8)
    centro(TITULO_PROYECTO, 14, bold=True, gap=8)
    pdf.ln(10)
    centro("Profesor:", 12, bold=True, gap=7)
    centro(PROFESOR, 12, gap=7)
    pdf.ln(3)
    centro("Equipo de Trabajo:", 12, bold=True, gap=7)
    for nombre in EQUIPO:
        centro(nombre, 12, gap=6.5)
    pdf.ln(8)
    centro("2026", 12, gap=7)

    # ---------------- 2.1 DESCRIPCIÓN ----------------
    pdf.add_page()
    seccion(pdf, "2.1 Descripción del Proyecto")
    parrafo(pdf,
        "Este proyecto consiste en un sistema de pronóstico de demanda de ventas basado en "
        "una Red Neuronal Recurrente (RNN) del tipo LSTM, desarrollado en Python y desplegado "
        "tanto en una interfaz web como en Docker. Su objetivo es predecir cuántas unidades de "
        "un producto se venderán al día siguiente, a partir de su historial de ventas. Este "
        "pronóstico es útil para gestionar el inventario, evitar faltantes y reducir el exceso "
        "de stock.")
    parrafo(pdf,
        "La solución parte del conjunto de datos \"Store Item Demand Forecasting\" (archivo "
        "train.csv) con 913,000 registros que cubren las ventas diarias de 50 productos en 10 "
        "tiendas durante 5 años (2013-2017). A partir de estos datos se realiza una etapa de "
        "preparación en la que se ordena la serie de tiempo de cada producto, se separan los "
        "datos de forma cronológica (el último año se reserva para prueba) y se construyen "
        "variables de calendario (día de la semana y mes) codificadas con seno y coseno para "
        "capturar la estacionalidad semanal y anual de la demanda.")
    parrafo(pdf,
        "El modelo se construye con TensorFlow/Keras y tiene DOS entradas: una rama recurrente "
        "(dos capas LSTM) que lee la secuencia de los últimos 30 días, y una rama densa que "
        "recibe explícitamente el día de la semana y el mes que se quiere predecir. Un aspecto "
        "importante es que el modelo se pre-entrena para los 500 productos (10 tiendas x 50 "
        "productos), de modo que la interfaz NO necesita entrenar nada en vivo: el usuario "
        "elige un producto y obtiene el pronóstico al instante.")
    parrafo(pdf,
        f"Evaluado sobre el último año (datos reales nunca vistos durante el entrenamiento), "
        f"el sistema alcanza en promedio un error absoluto medio (MAE) de "
        f"{R['MAE_promedio']} unidades y un MAPE de {R['MAPE_promedio']}% a lo largo de los "
        f"{R['combinaciones']} productos analizados; en el producto de ejemplo (tienda 1, "
        f"producto 1) el MAE es de {em['MAE']} unidades. Toda la solución fue además "
        f"empaquetada con Docker y publicada en Docker Hub, lo que permite ejecutarla en "
        f"cualquier equipo sin instalar dependencias manualmente.")

    # ---------------- 2.2 IMPLEMENTACIÓN Y DESPLIEGUE ----------------
    seccion(pdf, "2.2 Proceso de Implementación y Despliegue")
    parrafo(pdf,
        "El desarrollo siguió una secuencia lógica. Primero se preparó la base de datos: se "
        "filtró la serie de tiempo de cada producto, se ordenó por fecha y se generaron las "
        "variables de calendario. Las ventas se normalizaron al rango [0, 1] usando únicamente "
        "el conjunto de entrenamiento, para no filtrar información del futuro.")
    parrafo(pdf,
        "Después se diseñó el modelo con la API funcional de Keras, combinando la rama LSTM con "
        "la rama de calendario. El entrenamiento usó el optimizador Adam, la función de pérdida "
        "MSE y Early Stopping para detenerse automáticamente al dejar de mejorar y evitar el "
        "sobreajuste. Este proceso se ejecutó para los 500 productos y los resultados "
        "(predicciones, métricas y pronóstico) se almacenaron en caché, de manera que la "
        "aplicación pueda mostrarlos de inmediato.")
    parrafo(pdf,
        "En paralelo se implementó una interfaz web con Streamlit y gráficas interactivas "
        "(Plotly). Desde el navegador, el usuario elige la tienda y el producto y el panel "
        "muestra el pronóstico del día siguiente, qué tan confiable es y la comparación entre "
        "la predicción y la realidad. El flujo de despliegue de la interfaz es el siguiente:")
    lista_num(pdf, [
        "Ejecutar EJECUTAR_WEB.bat (o streamlit run src/app.py).",
        "Abrir la aplicación en el navegador desde http://localhost:8501.",
        "Elegir la tienda y el producto en la barra lateral.",
        "Visualizar el pronóstico, la confiabilidad y las gráficas al instante.",
    ])
    parrafo(pdf,
        "Para el despliegue empaquetado se utilizó Docker. Se creó un Dockerfile basado en "
        "python:3.12-slim con TensorFlow (versión CPU) que copia el código, el modelo ya "
        "entrenado y los datos. La imagen se construyó y se publicó en Docker Hub como "
        f"{IMG_DOCKER}, de modo que el sistema queda disponible sin instalar localmente cada "
        "paquete de Python.")

    # ---------------- 2.3 FUNCIONALIDAD ----------------
    seccion(pdf, "2.3 Funcionalidad")
    parrafo(pdf,
        "La funcionalidad principal del sistema es el pronóstico automático de ventas. El "
        "usuario selecciona un producto en la interfaz web y el panel muestra, sin necesidad "
        "de entrenar nada, cuántas unidades se estima que se venderán al día siguiente, junto "
        "con la fecha pronosticada y la última venta real registrada.")
    parrafo(pdf,
        "Además del número pronosticado, la interfaz traduce la calidad del modelo a un "
        "lenguaje sencillo: una PRECISIÓN en porcentaje (100 menos el error porcentual), el "
        "ERROR TÍPICO en unidades (MAE) y la venta promedio histórica. También presenta dos "
        "gráficas: la tendencia reciente con el punto pronosticado para mañana, y la "
        "comparación entre la predicción de la IA y las ventas reales durante todo el año de "
        "prueba, lo que permite validar visualmente que las predicciones son confiables.")

    # ---------------- CAPTURAS ----------------
    pdf.ln(1)
    seccion(pdf, "Capturas de la Interfaz y Funcionalidad")
    captura(pdf, "Captura 1. Panel principal de la interfaz web",
            "vista general del panel: barra lateral para elegir tienda y producto, tarjeta del "
            "pronóstico del día siguiente, indicadores de confiabilidad y gráficas interactivas.",
            DIR_CAP / "web_inicio.png", ancho=150)
    captura(pdf, "Captura 2. Pronóstico del día siguiente y confiabilidad",
            "el sistema muestra cuántas unidades se venderán al día siguiente y qué tan "
            "confiable es (precisión, error típico y venta promedio).",
            DIR_CAP / "web_pronostico.png", ancho=170)
    captura(pdf, "Captura 3. Tendencia reciente y punto pronosticado",
            "ventas de los últimos días (línea azul) y el punto pronosticado (amarillo) para "
            "el día siguiente, conectado con una línea punteada.",
            DIR_CAP / "web_grafica_pron.png", ancho=170)
    captura(pdf, "Captura 4. Predicción vs. realidad (año de prueba)",
            "comparación entre la predicción de la IA (rosa) y las ventas reales (azul) durante "
            "todo 2017, evidenciando que el modelo captura la estacionalidad.",
            DIR_CAP / "web_comparacion.png", ancho=170)
    captura(pdf, "Captura 5. Pronóstico para otro producto",
            "el modelo funciona para cualquiera de los 500 productos; aquí un producto de mayor "
            "volumen de ventas, seleccionado desde la misma interfaz.",
            DIR_CAP / "web_producto2.png", ancho=150)
    captura(pdf, "Captura 6. Ejecución del contenedor Docker",
            "el sistema empaquetado en Docker ejecutándose y entregando el pronóstico sin "
            "necesidad de instalar Python ni las librerías.",
            DIR_CAP / "terminal_docker.png", ancho=150)

    # ---------------- 2.4 RUTAS DE CÓDIGO GITHUB E IMÁGENES DOCKER --------
    pdf.add_page()
    seccion(pdf, "2.4 Rutas de Código GitHub e Imágenes Docker")
    subtitulo(pdf, "Rutas de Código en GitHub")
    parrafo(pdf, "Repositorio principal:")
    codigo(pdf, URL_GITHUB)
    subtitulo(pdf, "Rutas relevantes")
    vinetas(pdf, [
        "src/app.py — interfaz web de predicciones (Streamlit).",
        "src/nucleo.py — lógica de entrenamiento y evaluación reutilizable.",
        "src/precompute.py — pre-entrena los 500 productos y guarda el caché.",
        "src/datos.py — preparación de datos y variables de calendario.",
        "src/entrenar.py — entrenamiento del modelo de un producto.",
        "src/predecir.py — predicción del día siguiente por consola.",
        "src/config.py — configuración (tienda, producto, hiperparámetros).",
        "Dockerfile y requirements-docker.txt — contenedor de la aplicación.",
        "EJECUTAR_WEB.bat — lanza la interfaz web; EJECUTAR.bat — ejecuta la predicción.",
        "modelo/ y resultados/cache/ — modelo entrenado y resultados pre-calculados.",
    ])
    subtitulo(pdf, "Imagen Docker Generada")
    vinetas(pdf, [
        f"Imagen publicada: {IMG_DOCKER}",
        f"Disponible en: {URL_DOCKER}",
    ])
    subtitulo(pdf, "Comandos de Despliegue")
    parrafo(pdf, "Interfaz web (local):")
    codigo(pdf, "streamlit run src/app.py")
    parrafo(pdf, "Descargar y ejecutar la interfaz web con Docker "
                 "(luego abrir http://localhost:8501):")
    codigo(pdf, f"docker run --rm -p 8501:8501 {IMG_DOCKER}")
    parrafo(pdf, "Construir la imagen localmente:")
    codigo(pdf, f"docker build -t {IMG_DOCKER} .")

    pdf.output(str(SALIDA))
    print(f">> Memoria generada en: {SALIDA}")
    print(f">> Productos en caché usados para métricas: {R['combinaciones']}")


if __name__ == "__main__":
    main()
