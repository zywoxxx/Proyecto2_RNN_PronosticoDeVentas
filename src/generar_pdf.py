# -*- coding: utf-8 -*-
"""
generar_pdf.py
--------------
Genera el informe en PDF que explica todo el proyecto:
objetivo, datos, qué es una RNN/LSTM, metodología, arquitectura,
entrenamiento, resultados y cómo ejecutarlo. Embebe las gráficas
producidas por entrenar.py.

Uso:
    python generar_pdf.py
"""

import json
from pathlib import Path

from fpdf import FPDF
from PIL import Image as PILImage

import config

SALIDA_PDF = config.ROOT / "ProyectoRNN_Explicacion.pdf"
DIR_CAP = config.ROOT / "capturas"

# Paleta de colores (RGB)
AZUL = (31, 78, 121)
GRIS = (90, 90, 90)
ROJO = (200, 40, 40)


class Informe(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Sans", "I", 8)
        self.set_text_color(*GRIS)
        self.cell(0, 8, "Proyecto RNN — Pronóstico de ventas diarias con LSTM",
                  align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*AZUL)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-15)
        self.set_font("Sans", "I", 8)
        self.set_text_color(*GRIS)
        self.cell(0, 10, f"Página {self.page_no() - 1}", align="C")


def registrar_fuentes(pdf: FPDF):
    pdf.add_font("Sans", "", r"C:\Windows\Fonts\arial.ttf")
    pdf.add_font("Sans", "B", r"C:\Windows\Fonts\arialbd.ttf")
    pdf.add_font("Sans", "I", r"C:\Windows\Fonts\ariali.ttf")


def h1(pdf, texto):
    pdf.ln(2)
    pdf.set_font("Sans", "B", 14)
    pdf.set_text_color(*AZUL)
    pdf.multi_cell(0, 8, texto, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def h2(pdf, texto):
    pdf.set_font("Sans", "B", 11)
    pdf.set_text_color(40, 40, 40)
    pdf.multi_cell(0, 7, texto, new_x="LMARGIN", new_y="NEXT")


def parrafo(pdf, texto):
    pdf.set_font("Sans", "", 10.5)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, 5.6, texto, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def vinetas(pdf, items):
    pdf.set_font("Sans", "", 10.5)
    pdf.set_text_color(20, 20, 20)
    for it in items:
        pdf.cell(6, 5.6, "•")  # viñeta (bullet)
        pdf.multi_cell(0, 5.6, it, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def imagen(pdf, ruta, ancho=None, caption=None):
    ruta = Path(ruta)
    if not ruta.exists():
        return
    if ancho is None:
        ancho = pdf.epw
    x = (pdf.w - ancho) / 2
    pdf.image(str(ruta), x=x, w=ancho)
    if caption:
        pdf.set_font("Sans", "I", 8.5)
        pdf.set_text_color(*GRIS)
        pdf.multi_cell(0, 5, caption, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)


def tabla(pdf, filas, anchos):
    """Dibuja una tabla simple. `filas[0]` es el encabezado."""
    pdf.set_font("Sans", "B", 10)
    pdf.set_fill_color(*AZUL)
    pdf.set_text_color(255, 255, 255)
    for txt, w in zip(filas[0], anchos):
        pdf.cell(w, 8, txt, border=1, align="C", fill=True)
    pdf.ln()
    pdf.set_text_color(20, 20, 20)
    relleno = False
    for fila in filas[1:]:
        pdf.set_font("Sans", "", 10)
        pdf.set_fill_color(235, 240, 247)
        for txt, w in zip(fila, anchos):
            pdf.cell(w, 7, txt, border=1, align="C", fill=relleno)
        pdf.ln()
        relleno = not relleno
    pdf.ln(3)


def add_captura(pdf, ruta, titulo):
    """Inserta una imagen de captura a todo el ancho, con título y salto de
    página automático si no cabe en lo que queda de la hoja."""
    ruta = Path(ruta)
    if not ruta.exists():
        return
    with PILImage.open(ruta) as im:
        wpx, hpx = im.size
    disp_w = pdf.epw
    disp_h = disp_w * hpx / wpx
    cap_h = 6
    limite_inferior = pdf.h - pdf.b_margin
    avail = limite_inferior - pdf.get_y() - cap_h
    if disp_h > avail:                       # no cabe en lo que queda de la hoja
        if pdf.get_y() > pdf.t_margin + 40:  # si no estamos ya arriba, nueva página
            pdf.add_page()
            avail = limite_inferior - pdf.get_y() - cap_h
        if disp_h > avail:                   # aún muy alta -> ajustar al espacio
            disp_h = avail
            disp_w = disp_h * wpx / hpx
    pdf.set_font("Sans", "B", 9.5)
    pdf.set_text_color(*GRIS)
    pdf.multi_cell(0, 5, titulo, new_x="LMARGIN", new_y="NEXT")
    y = pdf.get_y()
    x = (pdf.w - disp_w) / 2
    pdf.image(str(ruta), x=x, y=y, w=disp_w)
    pdf.set_y(y + disp_h + 5)


def anexo_capturas(pdf):
    manifiesto = DIR_CAP / "_manifest.json"
    if not manifiesto.exists():
        return
    items = json.loads(manifiesto.read_text(encoding="utf-8"))

    pdf.add_page()
    h1(pdf, "Anexo A. Capturas del proyecto y del código")
    parrafo(pdf,
        "Se incluyen capturas de la estructura del proyecto, de la ejecución en la "
        "terminal y del código fuente de los archivos clave. Las versiones en alta "
        "resolución están en la carpeta capturas\\.")

    categorias = {"estructura": "A.1 Estructura del proyecto",
                  "terminal": "A.2 Ejecución en la terminal",
                  "codigo": "A.3 Código fuente"}
    cat_actual = None
    for it in items:
        cat = it["archivo"].split("_")[0]
        if cat != cat_actual:
            cat_actual = cat
            if pdf.get_y() > pdf.h - 60:    # evita encabezado huérfano
                pdf.add_page()
            h2(pdf, categorias.get(cat, ""))
        add_captura(pdf, DIR_CAP / it["archivo"], it["titulo"])


def main():
    m = json.loads(config.RUTA_METRICAS.read_text(encoding="utf-8"))
    met = m["metricas_test"]
    res = config.DIR_RESULTADOS

    pdf = Informe(orientation="P", unit="mm", format="A4")
    registrar_fuentes(pdf)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(20, 18, 20)

    # ---------------- PORTADA ----------------
    pdf.add_page()
    pdf.ln(40)
    pdf.set_font("Sans", "B", 24)
    pdf.set_text_color(*AZUL)
    pdf.multi_cell(0, 11, "Proyecto RNN", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Sans", "B", 15)
    pdf.set_text_color(40, 40, 40)
    pdf.multi_cell(0, 8,
                   "Pronóstico de las unidades vendidas de un producto\n"
                   "para el día siguiente mediante una Red Neuronal\n"
                   "Recurrente (LSTM)",
                   align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(14)
    imagen(pdf, res / "serie_historica.png", ancho=pdf.epw,
           caption="Serie histórica de ventas usada para entrenar el modelo.")
    pdf.ln(10)
    pdf.set_font("Sans", "", 12)
    pdf.set_text_color(*GRIS)
    pdf.multi_cell(0, 7,
                   "Autor: Alejandro Pacheco\n"
                   "Fecha: 31 de mayo de 2026\n"
                   "Tecnologías: Python 3.12 · TensorFlow/Keras · LSTM",
                   align="C", new_x="LMARGIN", new_y="NEXT")

    # ---------------- 1. INTRODUCCIÓN ----------------
    pdf.add_page()
    h1(pdf, "1. Introducción y objetivo")
    parrafo(pdf,
        "El objetivo de este proyecto es construir un modelo de inteligencia artificial "
        "capaz de predecir cuántas unidades de un producto se venderán al día siguiente, "
        "a partir del historial de ventas. Este tipo de pronóstico de demanda es muy útil "
        "en el mundo real: permite gestionar mejor el inventario, evitar quedarse sin "
        "existencias (faltantes) y no acumular producto de más (sobrestock).")
    parrafo(pdf,
        "Para lograrlo se utiliza una Red Neuronal Recurrente (RNN) del tipo LSTM, que es "
        "una arquitectura especialmente diseñada para trabajar con datos secuenciales y "
        "series de tiempo, como lo son las ventas día tras día.")
    h2(pdf, "Pregunta que responde el modelo")
    parrafo(pdf,
        "\"Dadas las ventas de los últimos {0} días de un producto, ¿cuántas unidades se "
        "venderán mañana?\"".format(m["ventana_dias"]))

    # ---------------- 2. DATOS ----------------
    h1(pdf, "2. Descripción de los datos")
    parrafo(pdf,
        "Se utiliza el conjunto de datos \"Store Item Demand Forecasting\" (archivo "
        "train.csv), que contiene el registro diario de ventas de 50 productos en 10 "
        "tiendas durante 5 años (del 1 de enero de 2013 al 31 de diciembre de 2017). "
        "En total son 913,000 registros con la siguiente estructura:")
    tabla(pdf,
          [["Columna", "Descripción", "Ejemplo"],
           ["date", "Fecha de la venta", "2013-01-01"],
           ["store", "Identificador de la tienda (1-10)", "1"],
           ["item", "Identificador del producto (1-50)", "1"],
           ["sales", "Unidades vendidas ese día", "13"]],
          anchos=[28, 95, 47])
    parrafo(pdf,
        "Para este proyecto nos enfocamos en una serie de tiempo concreta: las ventas "
        "diarias del producto {0} en la tienda {1} (1,826 días). El promedio histórico de "
        "ventas de este producto es de {2} unidades por día. En la gráfica de la portada "
        "se observan dos patrones claros que el modelo deberá aprender: una "
        "estacionalidad anual (las ventas suben en verano y bajan en invierno) y una "
        "ligera tendencia creciente año con año."
        .format(m["producto"], m["tienda"], m["venta_promedio_historica"]))

    # ---------------- 3. QUÉ ES UNA RNN ----------------
    pdf.add_page()
    h1(pdf, "3. ¿Qué es una RNN y por qué LSTM?")
    parrafo(pdf,
        "Una red neuronal tradicional procesa cada dato de forma independiente y no tiene "
        "\"memoria\". Eso es un problema con las series de tiempo, donde lo que pasó ayer "
        "influye en lo que pasará hoy. Una Red Neuronal Recurrente (RNN) resuelve esto: "
        "procesa la secuencia paso a paso y mantiene un estado interno (una memoria) que "
        "va arrastrando información de los días anteriores.")
    h2(pdf, "El problema de la memoria a largo plazo")
    parrafo(pdf,
        "Las RNN simples \"olvidan\" la información cuando las secuencias son largas "
        "(el llamado problema del desvanecimiento del gradiente). La LSTM (Long "
        "Short-Term Memory, memoria de corto-largo plazo) soluciona esto añadiendo "
        "compuertas que deciden qué información recordar, qué olvidar y qué usar para "
        "predecir. Esto le permite capturar patrones como la estacionalidad semanal y "
        "anual de las ventas.")
    vinetas(pdf, [
        "Compuerta de olvido: decide qué parte de la memoria anterior se descarta.",
        "Compuerta de entrada: decide qué información nueva se guarda.",
        "Compuerta de salida: decide qué se entrega como resultado de ese paso.",
    ])

    # ---------------- 4. METODOLOGÍA ----------------
    h1(pdf, "4. Metodología y preprocesamiento")
    h2(pdf, "4.1 Ventana deslizante (lookback)")
    parrafo(pdf,
        "El modelo aprende con el método de \"ventana deslizante\": se le muestran los "
        "valores de ventas de {0} días consecutivos y se le pide predecir el valor del día "
        "{1}. Luego la ventana se desplaza un día y se repite. Así se generan miles de "
        "ejemplos de entrenamiento a partir de la misma serie."
        .format(m["ventana_dias"], m["ventana_dias"] + 1))
    h2(pdf, "4.2 Normalización")
    parrafo(pdf,
        "Las ventas se escalan al rango [0, 1] con un MinMaxScaler. Las redes neuronales "
        "entrenan mejor y más rápido con valores pequeños y acotados. El escalador se "
        "ajusta usando SOLO los datos de entrenamiento para no \"filtrar\" información "
        "del futuro (evitar el data leakage).")
    h2(pdf, "4.3 División cronológica de los datos")
    parrafo(pdf,
        "A diferencia de otros problemas, en una serie de tiempo NO se pueden mezclar los "
        "datos al azar, porque se estaría usando el futuro para predecir el pasado. Por "
        "eso la división es cronológica: los primeros años se usan para entrenar y el "
        "último año ({0} días) se reserva como prueba, datos que el modelo nunca vio."
        .format(m["dias_test"]))
    h2(pdf, "4.4 Variables de calendario (día de la semana y mes)")
    parrafo(pdf,
        "Las ventas tienen una fuerte estacionalidad: ciertos días de la semana y ciertos "
        "meses venden más que otros. Por eso, además de las ventas, al modelo se le "
        "entrega el día de la semana y el mes, codificados con seno y coseno para que sean "
        "cíclicos (así el domingo queda \"junto\" al lunes, y diciembre junto a enero). "
        "Adicionalmente se le indica de forma explícita qué día de la semana y mes "
        "corresponde al día que está pronosticando. Gracias a estas variables el error "
        "disminuyó de forma notable frente a usar únicamente las ventas.")

    # ---------------- 5. ARQUITECTURA ----------------
    pdf.add_page()
    h1(pdf, "5. Arquitectura del modelo")
    nf = m.get("n_features", 5)
    parrafo(pdf,
        "El modelo combina DOS entradas mediante la API funcional de Keras. Una rama "
        "recurrente (dos capas LSTM apiladas) lee la secuencia histórica de los últimos "
        "{0} días, y una rama densa recibe explícitamente el calendario (día de la semana "
        "y mes) del día que se quiere predecir. Ambas ramas se combinan y producen la venta "
        "estimada. Se usa Dropout (apaga neuronas al azar) para evitar el sobreajuste. En "
        "total tiene {1:,} parámetros entrenables.".format(m["ventana_dias"], m["total_parametros"]))
    tabla(pdf,
          [["Parte", "Capa", "Función"],
           ["Entrada 1", f"Secuencia ({m['ventana_dias']} x {nf})", "Ventas + calendario de cada día"],
           ["Rama LSTM", "LSTM(64) + LSTM(32)", "Lee la historia y memoriza patrones"],
           ["Entrada 2", f"Calendario ({m.get('n_calendario', 4)})", "Día de la semana y mes a predecir"],
           ["Rama densa", "Dense(16)", "Procesa el calendario objetivo"],
           ["Unión", "Concatenate + Dense(16)", "Combina historia y calendario"],
           ["Salida", "Dense(1)", "Entrega la venta pronosticada"]],
          anchos=[26, 50, 94])
    parrafo(pdf,
        "Se entrena minimizando el error cuadrático medio (MSE) con el optimizador Adam. "
        "Se usa Early Stopping para detener el entrenamiento automáticamente cuando el "
        "modelo deja de mejorar en validación y así evitar el sobreajuste; en esta "
        "ejecución se detuvo en la época {0}.".format(m["epocas_realizadas"]))

    # ---------------- 6. ENTRENAMIENTO ----------------
    h1(pdf, "6. Entrenamiento")
    parrafo(pdf,
        "Durante el entrenamiento se vigila la pérdida (el error) tanto en los datos de "
        "entrenamiento como en los de validación. La siguiente gráfica muestra cómo el "
        "error disminuye y se estabiliza, señal de que el modelo aprendió sin "
        "memorizar de más.")
    imagen(pdf, res / "curva_perdida.png", ancho=140,
           caption="Evolución del error (MSE) por época en entrenamiento y validación.")

    # ---------------- 7. RESULTADOS ----------------
    pdf.add_page()
    h1(pdf, "7. Resultados y evaluación")
    parrafo(pdf,
        "El modelo se evaluó sobre el último año completo (datos nunca vistos). Se usaron "
        "tres métricas estándar de regresión:")
    tabla(pdf,
          [["Métrica", "Valor", "Significado"],
           ["MAE", f"{met['MAE']} uds", "Error promedio en unidades"],
           ["RMSE", f"{met['RMSE']} uds", "Error que penaliza fallos grandes"],
           ["MAPE", f"{met['MAPE_%']} %", "Error porcentual promedio"]],
          anchos=[35, 35, 100])
    parrafo(pdf,
        "Un MAE de {0} unidades significa que, en promedio, el pronóstico se desvía esa "
        "cantidad respecto a la venta real (sobre un promedio de {1} unidades diarias). "
        "En la gráfica se aprecia que la RNN no intenta adivinar el ruido aleatorio del "
        "día a día (que es impredecible), sino que aprende correctamente la tendencia y "
        "la estacionalidad: la línea de predicción sigue el centro del comportamiento "
        "real.".format(met["MAE"], m["venta_promedio_historica"]))
    imagen(pdf, res / "pred_vs_real.png", ancho=pdf.epw,
           caption="Ventas reales (azul) vs. predicción del modelo (rojo) en el año de prueba.")

    # ---------------- 8. PRONÓSTICO ----------------
    pdf.add_page()
    h1(pdf, "8. Pronóstico del día siguiente")
    parrafo(pdf,
        "Finalmente, el modelo cumple su objetivo principal: tomando los últimos {0} días "
        "reales disponibles (hasta el {1}), predice las ventas del día siguiente."
        .format(m["ventana_dias"], m["fecha_ultimo_dato"]))
    pdf.set_font("Sans", "B", 13)
    pdf.set_text_color(*ROJO)
    pdf.multi_cell(0, 8,
        "Pronóstico para el {0}:  {1} unidades  (aprox. {2})".format(
            m["fecha_pronostico"], m["pronostico_unidades"],
            round(m["pronostico_unidades"])),
        align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    imagen(pdf, res / "pronostico_siguiente_dia.png", ancho=150,
           caption="Últimos 60 días reales y el punto pronosticado para el día siguiente.")

    # ---------------- 9. CÓMO EJECUTAR ----------------
    h1(pdf, "9. Cómo ejecutar el proyecto")
    parrafo(pdf, "El proyecto está en P:\\ProyectoRNN. Pasos desde una terminal:")
    pdf.set_font("Courier", "", 9.5)
    pdf.set_fill_color(245, 245, 245)
    pdf.set_text_color(0, 0, 0)
    codigo = (
        "# 1) Activar el entorno (Python 3.12 + TensorFlow)\n"
        ".venv\\Scripts\\activate\n\n"
        "# 2) Entrenar el modelo y generar graficas/metricas\n"
        "python src\\entrenar.py\n\n"
        "# 3) Predecir las ventas del dia siguiente\n"
        "python src\\predecir.py\n\n"
        "# 4) Regenerar este PDF\n"
        "python src\\generar_pdf.py")
    pdf.multi_cell(0, 5, codigo, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    parrafo(pdf,
        "Para pronosticar OTRO producto o tienda, basta con cambiar las variables TIENDA "
        "y PRODUCTO en el archivo src\\config.py y volver a entrenar.")

    # ---------------- 10. CONCLUSIONES ----------------
    h1(pdf, "10. Conclusiones y mejoras futuras")
    parrafo(pdf,
        "Se construyó exitosamente una Red Neuronal Recurrente LSTM que aprende los "
        "patrones de demanda de un producto y pronostica las ventas del día siguiente con "
        "un error promedio de unas {0} unidades. El modelo captura correctamente la "
        "estacionalidad y la tendencia de la serie.".format(met["MAE"]))
    h2(pdf, "Posibles mejoras")
    vinetas(pdf, [
        "Añadir días festivos y eventos especiales como variables adicionales.",
        "Incluir información de promociones o precios si estuviera disponible.",
        "Entrenar un modelo global que aprenda de todos los productos a la vez.",
        "Pronosticar varios días al futuro (horizonte múltiple), no solo el siguiente.",
        "Comparar la LSTM contra modelos clásicos como SARIMA o Prophet.",
    ])

    # ---------------- ANEXO A: CAPTURAS ----------------
    anexo_capturas(pdf)

    pdf.output(str(SALIDA_PDF))
    print(f">> PDF generado en: {SALIDA_PDF}")


if __name__ == "__main__":
    main()
