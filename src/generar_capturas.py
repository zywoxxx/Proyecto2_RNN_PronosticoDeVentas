# -*- coding: utf-8 -*-
"""
generar_capturas.py
-------------------
Genera "capturas" (imágenes PNG) del proyecto para el informe:
  - Estructura de carpetas (estilo terminal).
  - Salida real de la terminal al ENTRENAR y al PREDECIR.
  - Código fuente de los archivos clave (entrenar.py y datos.py) con
    resaltado de sintaxis, números de línea y barra de título tipo editor.

Las imágenes se guardan en la carpeta 'capturas/' y se anota un
'capturas/_manifest.json' que usa generar_pdf.py para insertarlas en el PDF.

Uso:
    python generar_capturas.py
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, Operator, String

import config

DIR_CAP = config.ROOT / "capturas"
SRC = config.ROOT / "src"
DIR_CAP.mkdir(parents=True, exist_ok=True)

# --- Fuentes monoespaciadas (Consolas en Windows) ---
RUTA_MONO = r"C:\Windows\Fonts\consola.ttf"
RUTA_MONO_B = r"C:\Windows\Fonts\consolab.ttf"
TAM = 22
FUENTE = ImageFont.truetype(RUTA_MONO, TAM)
FUENTE_B = ImageFont.truetype(RUTA_MONO_B, TAM)
CW = FUENTE.getlength("M")              # ancho de carácter (monoespaciado)
_asc, _desc = FUENTE.getmetrics()
LH = _asc + _desc + 6                   # alto de línea

# --- Paleta tipo Monokai ---
BG = (39, 40, 34)
GUTTER_BG = (30, 31, 27)
GUTTER_FG = (128, 128, 120)
TITLEBAR = (60, 62, 54)
TXT = (248, 248, 242)
ROJO_D = (255, 95, 86); AMA_D = (255, 189, 46); VER_D = (39, 201, 63)

MAXLINEAS = 38      # líneas por imagen (para que quepa legible en una página)


def color_token(tok):
    if tok in Comment:        return (130, 126, 105)
    if tok in Keyword:        return (249, 38, 114)
    if tok in String:         return (230, 219, 116)
    if tok in Number:         return (174, 129, 255)
    if tok in Name.Function:  return (166, 226, 46)
    if tok in Name.Class:     return (166, 226, 46)
    if tok in Name.Decorator: return (166, 226, 46)
    if tok in Name.Builtin:   return (102, 217, 239)
    if tok in Operator:       return (249, 38, 114)
    return TXT


def tokenizar_por_lineas(texto):
    """Devuelve una lista de líneas; cada línea es una lista de (color, texto)."""
    lineas = [[]]
    for tok, val in lex(texto, PythonLexer()):
        col = color_token(tok)
        partes = val.split("\n")
        for i, p in enumerate(partes):
            if i > 0:
                lineas.append([])
            if p:
                lineas[-1].append((col, p))
    if lineas and not lineas[-1]:
        lineas.pop()
    return lineas


def _dibujar(sublineas, titulo, ruta, gutter, num0):
    n = len(sublineas)
    max_chars = max((sum(len(t) for _, t in ln) for ln in sublineas), default=1)
    max_chars = max(max_chars, len(titulo) + 6)

    left = 16
    if gutter:
        digitos = len(str(num0 + n))
        gutter_w = digitos * CW
        num_x_right = left + gutter_w
        text_x0 = num_x_right + 16
    else:
        gutter_w = 0
        text_x0 = left

    title_h = int(LH + 18)
    W = int(text_x0 + max_chars * CW + left)
    H = int(title_h + 14 + n * LH + 14)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Barra de título tipo editor (con los 3 botones)
    d.rectangle([0, 0, W, title_h], fill=TITLEBAR)
    cy = title_h // 2
    r = int(TAM * 0.28)
    for i, c in enumerate((ROJO_D, AMA_D, VER_D)):
        cx = 18 + i * (r * 2 + 10)
        d.ellipse([cx, cy - r, cx + 2 * r, cy + r], fill=c)
    d.text((18 + 3 * (r * 2 + 10) + 14, cy - LH // 2 + 2), titulo, font=FUENTE_B, fill=TXT)

    # Canalón de números de línea
    if gutter:
        d.rectangle([0, title_h, int(num_x_right + 8), H], fill=GUTTER_BG)

    y0 = title_h + 14
    for i, ln in enumerate(sublineas):
        y = y0 + i * LH
        if gutter:
            ns = str(num0 + i)
            d.text((num_x_right - len(ns) * CW, y), ns, font=FUENTE, fill=GUTTER_FG)
        x = text_x0
        for col, t in ln:
            d.text((x, y), t, font=FUENTE, fill=col)
            x += len(t) * CW
    img.save(ruta)


def render(lineas, titulo, base, gutter, num0=1):
    """Renderiza `lineas` en una o varias imágenes (si no caben). Devuelve rutas."""
    rutas = []
    nch = max(1, math.ceil(len(lineas) / MAXLINEAS))
    for c in range(nch):
        sub = lineas[c * MAXLINEAS:(c + 1) * MAXLINEAS]
        if not sub:
            break
        suf = f"_{c + 1:02d}" if nch > 1 else ""
        tit = titulo + (f"   ({c + 1}/{nch})" if nch > 1 else "")
        ruta = DIR_CAP / f"{base}{suf}.png"
        _dibujar(sub, tit, ruta, gutter, num0 + c * MAXLINEAS)
        rutas.append(ruta)
    return rutas


# ---------- Conversión de texto plano a líneas con color ----------
def lineas_terminal(texto):
    out = []
    for s in texto.replace("\r", "").split("\n"):
        st = s.rstrip()
        low = st.strip()
        if low.startswith(">>"):
            col = (166, 226, 46)
        elif low.startswith("==="):
            col = (102, 217, 239)
        elif "trica" in st or "Pron" in st:
            col = (255, 213, 79)
        else:
            col = (220, 220, 220)
        out.append([(col, st)] if st else [(TXT, "")])
    while out and len(out[-1]) == 1 and out[-1][0][1] == "":
        out.pop()
    return out


def lineas_estructura(arbol):
    out = []
    for s in arbol:
        col = (102, 217, 239) if s.rstrip().endswith("\\") else (220, 220, 220)
        out.append([(col, s)])
    return out


def ejecutar(script):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
           "TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0"}
    r = subprocess.run([sys.executable, str(SRC / script)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    return r.stdout or ""


def main():
    manifest = []

    # 1) Estructura del proyecto
    arbol = [
        "P:\\ProyectoRNN\\",
        "|",
        "+- src\\                        (codigo fuente)",
        "|   |- config.py               parametros: tienda, producto, ventana...",
        "|   |- datos.py                carga y preparacion de los datos",
        "|   |- entrenar.py             entrena la RNN-LSTM  (script principal)",
        "|   |- predecir.py             predice el dia siguiente",
        "|   |- generar_pdf.py          genera el informe PDF",
        "|   `- generar_capturas.py     genera estas capturas",
        "|",
        "+- modelo\\                     (modelo ya entrenado)",
        "|   |- modelo_lstm.keras",
        "|   |- scaler.pkl",
        "|   `- info.json",
        "|",
        "+- resultados\\                 (graficas y metricas)",
        "|   |- serie_historica.png",
        "|   |- curva_perdida.png",
        "|   |- pred_vs_real.png",
        "|   |- pronostico_siguiente_dia.png",
        "|   `- metricas.json",
        "|",
        "+- capturas\\                   (estas imagenes)",
        "+- .venv\\                      (Python 3.12 + TensorFlow/Keras)",
        "+- requirements.txt",
        "+- README.md",
        "`- ProyectoRNN_Explicacion.pdf",
    ]
    for p in render(lineas_estructura(arbol), "Estructura del proyecto", "estructura_proyecto", gutter=False):
        manifest.append({"archivo": p.name, "titulo": "Estructura de carpetas del proyecto"})

    # 2) Terminal: predicción (rápida)
    print(">> Capturando salida de predecir.py ...")
    out_pred = ejecutar("predecir.py")
    for p in render(lineas_terminal(out_pred), "Terminal  -  python src\\predecir.py", "terminal_prediccion", gutter=False):
        manifest.append({"archivo": p.name, "titulo": "Ejecución de la predicción del día siguiente"})

    # 3) Terminal: entrenamiento (usa log cacheado si existe)
    log_ent = DIR_CAP / "_log_entrenamiento.txt"
    if log_ent.exists() and log_ent.read_text(encoding="utf-8").strip():
        out_ent = log_ent.read_text(encoding="utf-8")
        print(">> Reutilizando log de entrenamiento cacheado.")
    else:
        print(">> Entrenando para capturar la salida (puede tardar ~1 min) ...")
        out_ent = ejecutar("entrenar.py")
        log_ent.write_text(out_ent, encoding="utf-8")
    for p in render(lineas_terminal(out_ent), "Terminal  -  python src\\entrenar.py", "terminal_entrenamiento", gutter=False):
        manifest.append({"archivo": p.name, "titulo": "Ejecución del entrenamiento del modelo"})

    # 4) Código fuente clave
    for archivo, base, etiqueta in [
        ("entrenar.py", "codigo_entrenar", "Código: src/entrenar.py (modelo y entrenamiento)"),
        ("datos.py", "codigo_datos", "Código: src/datos.py (preparación de datos)"),
    ]:
        print(f">> Renderizando código de {archivo} ...")
        texto = (SRC / archivo).read_text(encoding="utf-8")
        lineas = tokenizar_por_lineas(texto)
        for p in render(lineas, f"src\\{archivo}", base, gutter=True):
            manifest.append({"archivo": p.name, "titulo": etiqueta})

    (DIR_CAP / "_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n>> {len(manifest)} capturas generadas en {DIR_CAP}")


if __name__ == "__main__":
    main()
