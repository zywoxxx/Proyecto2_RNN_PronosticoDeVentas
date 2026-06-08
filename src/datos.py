# -*- coding: utf-8 -*-
"""
datos.py
--------
Funciones de carga y preparación de los datos para la RNN.

Mejora respecto a la versión univariada: además de las ventas, a cada día se
le añaden VARIABLES DE CALENDARIO (día de la semana y mes), porque las ventas
tienen una fuerte estacionalidad semanal y anual. Esto se codifica con
seno/coseno para que sea cíclico (el domingo está "cerca" del lunes).

El modelo recibe DOS entradas:
  1) la secuencia de los últimos VENTANA días -> [venta, calendario(4)]  (5 columnas)
  2) el calendario del DÍA QUE SE QUIERE PREDECIR (4 columnas), para decirle
     explícitamente qué día de la semana y mes va a pronosticar.

Pasos:
  1) Cargar train.csv y filtrar UNA serie (tienda + producto).
  2) Calcular las variables de calendario de cada fecha.
  3) Separar train / test de forma CRONOLÓGICA (el último año es prueba).
  4) Normalizar SOLO las ventas a [0, 1] usando únicamente el entrenamiento.
  5) Construir ventanas deslizantes con las dos entradas.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config

# Número de columnas de calendario (dow_sin, dow_cos, mes_sin, mes_cos)
N_CALENDARIO = 4
# Columnas por paso de la secuencia: venta normalizada + calendario
N_FEATURES = 1 + N_CALENDARIO


def cargar_serie(tienda: int, producto: int, df: pd.DataFrame = None) -> pd.DataFrame:
    """Carga train.csv y devuelve la serie diaria de ventas de un producto.

    Devuelve un DataFrame con columnas: fecha (datetime) y ventas (int),
    ordenado de la fecha más antigua a la más reciente.

    Si se pasa `df` (ya cargado en memoria) se reutiliza, evitando releer el CSV
    completo en cada llamada (clave al pre-entrenar muchos productos).
    """
    if df is None:
        df = pd.read_csv(config.RUTA_DATOS, parse_dates=["date"])
    serie = (
        df[(df["store"] == tienda) & (df["item"] == producto)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    serie = serie.rename(columns={"date": "fecha", "sales": "ventas"})
    return serie[["fecha", "ventas"]]


def caracteristicas_calendario(fechas) -> np.ndarray:
    """Convierte fechas en variables de calendario cíclicas.

    Devuelve una matriz (n, 4): [dow_sin, dow_cos, mes_sin, mes_cos].
    Se usa seno/coseno para que el patrón sea continuo y cíclico.
    """
    f = pd.DatetimeIndex(pd.to_datetime(fechas))
    dow = f.dayofweek.values          # 0 = lunes ... 6 = domingo
    mes = f.month.values              # 1 ... 12
    return np.stack([
        np.sin(2 * np.pi * dow / 7),
        np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * (mes - 1) / 12),
        np.cos(2 * np.pi * (mes - 1) / 12),
    ], axis=1).astype("float32")


def preparar_datos(tienda: int, producto: int, ventana: int, dias_test: int,
                   df: pd.DataFrame = None):
    """Prepara los conjuntos de entrenamiento y prueba para el modelo de 2 entradas.

    Devuelve un diccionario con:
      - serie: DataFrame original (fecha, ventas)
      - X_seq_train / X_seq_test: ventanas (n, ventana, 5)
      - X_cal_train / X_cal_test: calendario del día objetivo (n, 4)
      - y_train / y_test: venta normalizada del día objetivo (n, 1)
      - scaler: el MinMaxScaler ajustado (para des-normalizar)
      - fechas_test: fecha de cada predicción de test
      - n_features, n_calendario
    """
    serie = cargar_serie(tienda, producto, df=df)
    ventas = serie["ventas"].values.astype("float32").reshape(-1, 1)
    cal = caracteristicas_calendario(serie["fecha"].values)        # (N, 4)
    N = len(ventas)
    corte = N - dias_test                                          # inicio del test

    # --- Normalización [0,1] ajustada SOLO con el entrenamiento ---
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(ventas[:corte])
    ventas_esc = scaler.transform(ventas).astype("float32")        # (N, 1)

    # Matriz de la secuencia: venta normalizada + calendario de cada día
    F = np.concatenate([ventas_esc, cal], axis=1)                  # (N, 5)

    def construir(indices_objetivo):
        Xs, Xc, ys = [], [], []
        for t in indices_objetivo:
            Xs.append(F[t - ventana:t])    # los `ventana` días previos al día t
            Xc.append(cal[t])              # calendario del día t (objetivo)
            ys.append(ventas_esc[t, 0])    # venta (normalizada) del día t
        return (np.array(Xs, dtype="float32"),
                np.array(Xc, dtype="float32"),
                np.array(ys, dtype="float32").reshape(-1, 1))

    X_seq_train, X_cal_train, y_train = construir(range(ventana, corte))
    X_seq_test, X_cal_test, y_test = construir(range(corte, N))
    fechas_test = serie["fecha"].values[corte:]

    return {
        "serie": serie,
        "X_seq_train": X_seq_train, "X_cal_train": X_cal_train, "y_train": y_train,
        "X_seq_test": X_seq_test, "X_cal_test": X_cal_test, "y_test": y_test,
        "scaler": scaler,
        "fechas_test": fechas_test,
        "n_features": N_FEATURES,
        "n_calendario": N_CALENDARIO,
    }
