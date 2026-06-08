# -*- coding: utf-8 -*-
"""
config.py
---------
Configuración central del proyecto RNN de pronóstico de ventas.

Aquí se definen las rutas y los hiperparámetros del modelo en un solo lugar,
para que sea fácil cambiar el producto a predecir o ajustar el entrenamiento
sin tocar el resto del código.
"""

import os
from pathlib import Path

# --- Rutas del proyecto ---------------------------------------------------
# ROOT = carpeta raíz del proyecto (un nivel arriba de /src)
ROOT = Path(__file__).resolve().parent.parent

# Archivo de datos histórico de ventas (dataset "Store Item Demand Forecasting").
# Se puede sobreescribir con la variable de entorno RNN_DATA (lo usa Docker).
# Si no, intenta primero el dataset local del proyecto y luego la ruta original.
_DEFAULT_DATOS = ROOT / "data" / "train.csv"
if not _DEFAULT_DATOS.exists():
    _DEFAULT_DATOS = Path(r"P:\downl2\train.csv")
RUTA_DATOS = Path(os.environ.get("RNN_DATA", str(_DEFAULT_DATOS)))

# Carpetas de salida
DIR_MODELO = ROOT / "modelo"
DIR_RESULTADOS = ROOT / "resultados"

# Archivos generados
RUTA_MODELO = DIR_MODELO / "modelo_lstm.keras"   # red neuronal entrenada
RUTA_SCALER = DIR_MODELO / "scaler.pkl"          # normalizador de los datos
RUTA_INFO = DIR_MODELO / "info.json"             # config con la que se entrenó
RUTA_METRICAS = DIR_RESULTADOS / "metricas.json" # métricas de evaluación

# --- Selección del producto a pronosticar ---------------------------------
# El dataset tiene 10 tiendas (1-10) y 50 productos (1-50). Elegimos una
# serie de tiempo concreta: ventas diarias de un producto en una tienda.
TIENDA = 1
PRODUCTO = 1

# --- Hiperparámetros del modelo -------------------------------------------
# Cuántos días de historia usa la red para predecir el día siguiente.
VENTANA = 30          # ventana deslizante (lookback) en días

# Tamaño del conjunto de prueba: usamos el último año como test (días).
DIAS_TEST = 365

# Porcentaje del entrenamiento reservado para validación (early stopping).
FRAC_VALIDACION = 0.15

# Parámetros de entrenamiento
EPOCAS = 80
BATCH = 32
PACIENCIA = 10        # épocas sin mejorar antes de detener (early stopping)
SEMILLA = 42          # para resultados reproducibles
