# -*- coding: utf-8 -*-
"""
nucleo.py
---------
Funciones reutilizables de entrenamiento/evaluación del modelo, para que tanto
los scripts de consola como la interfaz web (app.py) usen la misma lógica.

Función principal: entrenar_serie(...) entrena la RNN-LSTM de dos entradas para
un producto y devuelve métricas, predicciones y el pronóstico del día siguiente.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import keras
from keras import layers

import config
from datos import preparar_datos, caracteristicas_calendario


def construir_modelo(ventana: int, n_features: int, n_cal: int) -> keras.Model:
    """Modelo de dos entradas: rama LSTM (secuencia) + rama densa (calendario)."""
    entrada_seq = keras.Input(shape=(ventana, n_features), name="secuencia")
    x = layers.LSTM(64, return_sequences=True)(entrada_seq)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)

    entrada_cal = keras.Input(shape=(n_cal,), name="calendario")
    c = layers.Dense(16, activation="relu")(entrada_cal)

    z = layers.Concatenate()([x, c])
    z = layers.Dropout(0.2)(z)
    z = layers.Dense(16, activation="relu")(z)
    salida = layers.Dense(1)(z)

    modelo = keras.Model([entrada_seq, entrada_cal], salida, name="RNN_LSTM_ventas")
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return modelo


def calcular_metricas(real: np.ndarray, pred: np.ndarray) -> dict:
    real = real.flatten(); pred = pred.flatten()
    mae = float(np.mean(np.abs(real - pred)))
    rmse = float(np.sqrt(np.mean((real - pred) ** 2)))
    mask = real != 0
    mape = float(np.mean(np.abs((real[mask] - pred[mask]) / real[mask])) * 100)
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "MAPE_%": round(mape, 2)}


class _Progreso(keras.callbacks.Callback):
    """Llama a una función externa al terminar cada época (para barras de progreso)."""
    def __init__(self, total, cb):
        super().__init__(); self.total = total; self.cb = cb

    def on_epoch_end(self, epoch, logs=None):
        if self.cb:
            self.cb(epoch + 1, self.total, logs or {})


def entrenar_serie(tienda, producto, ventana=30, epocas=60, dias_test=365,
                   frac_val=0.15, semilla=42, progreso=None, df=None, batch=32):
    """Entrena el modelo para un producto y devuelve resultados listos para graficar."""
    keras.utils.set_random_seed(semilla)
    d = preparar_datos(tienda, producto, ventana, dias_test, df=df)
    serie = d["serie"]; scaler = d["scaler"]
    n_feat = d["n_features"]; n_cal = d["n_calendario"]
    Xs_tr, Xc_tr, y_tr = d["X_seq_train"], d["X_cal_train"], d["y_train"]
    Xs_te, Xc_te, y_te = d["X_seq_test"], d["X_cal_test"], d["y_test"]

    n_val = max(1, int(len(y_tr) * frac_val))
    Xs_v, Xc_v, y_v = Xs_tr[-n_val:], Xc_tr[-n_val:], y_tr[-n_val:]
    Xs_t, Xc_t, y_t = Xs_tr[:-n_val], Xc_tr[:-n_val], y_tr[:-n_val]

    modelo = construir_modelo(ventana, n_feat, n_cal)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=4, min_lr=1e-5),
        _Progreso(epocas, progreso),
    ]
    history = modelo.fit(
        [Xs_t, Xc_t], y_t,
        validation_data=([Xs_v, Xc_v], y_v),
        epochs=epocas, batch_size=batch, shuffle=True,
        callbacks=callbacks, verbose=0,
    )

    # Evaluación en el conjunto de prueba (des-normalizando)
    pred_real = scaler.inverse_transform(modelo.predict([Xs_te, Xc_te], verbose=0))
    y_test_real = scaler.inverse_transform(y_te)
    metricas = calcular_metricas(y_test_real, pred_real)

    # Pronóstico del día siguiente
    ventas = serie["ventas"].values.astype("float32").reshape(-1, 1)
    cal = caracteristicas_calendario(serie["fecha"].values)
    F_full = np.concatenate([scaler.transform(ventas), cal], axis=1)
    ultima_seq = F_full[-ventana:].reshape(1, ventana, n_feat)
    fecha_sig = serie["fecha"].values[-1] + np.timedelta64(1, "D")
    cal_sig = caracteristicas_calendario([fecha_sig])
    pron = float(scaler.inverse_transform(
        modelo.predict([ultima_seq, cal_sig], verbose=0))[0, 0])

    return {
        "serie": serie,
        "fechas_test": d["fechas_test"],
        "y_test_real": y_test_real.flatten(),
        "pred_real": pred_real.flatten(),
        "metricas": metricas,
        "history": history.history,
        "pronostico": round(pron, 2),
        "fecha_pronostico": np.datetime_as_string(fecha_sig, unit="D"),
        "fecha_ultimo_dato": np.datetime_as_string(serie["fecha"].values[-1], unit="D"),
        "ultima_venta": int(ventas[-1, 0]),
        "epocas_realizadas": len(history.history["loss"]),
        "total_parametros": int(modelo.count_params()),
        "promedio_historico": round(float(serie["ventas"].mean()), 2),
    }
