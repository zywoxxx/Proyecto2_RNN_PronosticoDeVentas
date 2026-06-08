# -*- coding: utf-8 -*-
"""
entrenar_externo.py
-------------------
Entrena el MISMO modelo LSTM del proyecto, pero con OTRO conjunto de datos
descargado de internet. Sirve para demostrar que la arquitectura generaliza a
cualquier serie de tiempo diaria, no solo al dataset original de ventas.

Dataset usado (público, real):
  "Daily Minimum Temperatures" (Melbourne, 1981-1990) -> 3,650 días.
  Fuente: repositorio de datasets de Jason Brownlee (GitHub).
  Columnas: Date, Temp  (se trata "Temp" como el valor diario a pronosticar).

Lo que hace:
  1) Descarga el CSV desde internet.
  2) Construye variables de calendario (igual que el proyecto).
  3) Separa train/test cronológicamente y normaliza con SOLO el train.
  4) Entrena el modelo de dos entradas (LSTM + calendario).
  5) Evalúa en el último tramo (datos no vistos) y pronostica el día siguiente.
  6) Guarda una gráfica en resultados/externo/.

Uso:
    python src/entrenar_externo.py
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import keras

import config
from datos import caracteristicas_calendario
from nucleo import construir_modelo, calcular_metricas

URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
       "daily-min-temperatures.csv")
NOMBRE = "daily-min-temperatures.csv"
COL_FECHA = "Date"
COL_VALOR = "Temp"
UNIDAD = "°C"

VENTANA = 30
EPOCAS = 60
BATCH = 128
FRAC_TEST = 0.2
SEMILLA = 42

DIR_DATOS = config.ROOT / "data" / "externo"
DIR_OUT = config.DIR_RESULTADOS / "externo"


def descargar():
    DIR_DATOS.mkdir(parents=True, exist_ok=True)
    destino = DIR_DATOS / NOMBRE
    if destino.exists() and destino.stat().st_size > 0:
        print(f">> Ya existe: {destino}")
        return destino
    print(f">> Descargando de internet:\n   {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        destino.write_bytes(r.read())
    print(f">> Guardado en: {destino}  ({destino.stat().st_size:,} bytes)")
    return destino


def main():
    ruta = descargar()
    df = pd.read_csv(ruta)
    df[COL_FECHA] = pd.to_datetime(df[COL_FECHA])
    df = df.sort_values(COL_FECHA).reset_index(drop=True)
    valores = pd.to_numeric(df[COL_VALOR], errors="coerce")
    df = df.loc[valores.notna()].reset_index(drop=True)
    fechas = df[COL_FECHA].values
    serie = df[COL_VALOR].astype("float32").values.reshape(-1, 1)
    N = len(serie)
    print(f">> Serie cargada: {N:,} días "
          f"({pd.Timestamp(fechas[0]).date()} -> {pd.Timestamp(fechas[-1]).date()})")

    # --- preparación (idéntica al proyecto) ---
    keras.utils.set_random_seed(SEMILLA)
    cal = caracteristicas_calendario(fechas)
    dias_test = int(N * FRAC_TEST)
    corte = N - dias_test

    scaler = MinMaxScaler((0, 1))
    scaler.fit(serie[:corte])
    serie_esc = scaler.transform(serie).astype("float32")
    F = np.concatenate([serie_esc, cal], axis=1)
    n_feat = F.shape[1]

    def construir(rango):
        Xs, Xc, ys = [], [], []
        for t in rango:
            Xs.append(F[t - VENTANA:t]); Xc.append(cal[t]); ys.append(serie_esc[t, 0])
        return (np.array(Xs, "float32"), np.array(Xc, "float32"),
                np.array(ys, "float32").reshape(-1, 1))

    Xs_tr, Xc_tr, y_tr = construir(range(VENTANA, corte))
    Xs_te, Xc_te, y_te = construir(range(corte, N))
    fechas_test = fechas[corte:]

    n_val = max(1, int(len(y_tr) * 0.15))
    val = (Xs_tr[-n_val:], Xc_tr[-n_val:], y_tr[-n_val:])
    Xs_t, Xc_t, y_t = Xs_tr[:-n_val], Xc_tr[:-n_val], y_tr[:-n_val]

    # --- entrenamiento ---
    modelo = construir_modelo(VENTANA, n_feat, cal.shape[1])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                         restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=4, min_lr=1e-5)]
    print(">> Entrenando el modelo LSTM con los datos externos...")
    h = modelo.fit([Xs_t, Xc_t], y_t, validation_data=([val[0], val[1]], val[2]),
                   epochs=EPOCAS, batch_size=BATCH, verbose=0, callbacks=cbs)

    # --- evaluación ---
    pred = scaler.inverse_transform(modelo.predict([Xs_te, Xc_te], verbose=0))
    real = scaler.inverse_transform(y_te)
    met = calcular_metricas(real, pred)

    # --- pronóstico del día siguiente ---
    ult_seq = F[-VENTANA:].reshape(1, VENTANA, n_feat)
    fecha_sig = fechas[-1] + np.timedelta64(1, "D")
    cal_sig = caracteristicas_calendario([fecha_sig])
    pron = float(scaler.inverse_transform(
        modelo.predict([ult_seq, cal_sig], verbose=0))[0, 0])

    print("\n========== RESULTADO CON DATOS DE INTERNET ==========")
    print(f"Dataset: Daily Minimum Temperatures (Melbourne)")
    print(f"Días totales: {N:,}  |  entrenamiento: {corte:,}  |  prueba: {dias_test:,}")
    print(f"Épocas realizadas: {len(h.history['loss'])}")
    print(f"MAE  = {met['MAE']} {UNIDAD}")
    print(f"RMSE = {met['RMSE']} {UNIDAD}")
    print(f"MAPE = {met['MAPE_%']} %")
    print(f"Pronóstico para {np.datetime_as_string(fecha_sig, unit='D')}: "
          f"{pron:.2f} {UNIDAD}")
    print("=====================================================")

    # --- gráfica ---
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 4.5))
    plt.plot(fechas_test, real.flatten(), color="#0ea5b7", lw=1.1, label="Real")
    plt.plot(fechas_test, pred.flatten(), color="#e0529c", lw=1.3, ls="--",
             label="Predicción IA")
    plt.title("Modelo LSTM entrenado con datos de internet\n"
              f"Daily Minimum Temperatures — MAE={met['MAE']} {UNIDAD}, "
              f"MAPE={met['MAPE_%']}%")
    plt.ylabel(f"Temperatura mínima ({UNIDAD})"); plt.legend()
    plt.tight_layout()
    salida = DIR_OUT / "externo_pred_vs_real.png"
    plt.savefig(salida, dpi=120); plt.close()
    print(f">> Gráfica guardada en: {salida}")


if __name__ == "__main__":
    main()
