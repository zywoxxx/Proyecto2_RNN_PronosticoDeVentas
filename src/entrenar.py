# -*- coding: utf-8 -*-
"""
entrenar.py  (script principal)
-------------------------------
Construye, entrena y evalúa la Red Neuronal Recurrente (LSTM) que predice
las ventas del día siguiente de un producto.

Modelo de DOS entradas (API funcional de Keras):
  - Rama recurrente (LSTM): lee la secuencia de los últimos días
    (ventas + calendario de cada día).
  - Rama densa: recibe explícitamente el calendario (día de la semana y mes)
    del día que se quiere predecir.
Ambas ramas se combinan para dar la venta pronosticada.

Al terminar guarda el modelo, el scaler, la configuración, las métricas y las
gráficas.

Uso:
    python entrenar.py
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import keras
from keras import layers

import config
from datos import preparar_datos, caracteristicas_calendario


# --------------------------------------------------------------------------
# 1) Reproducibilidad
# --------------------------------------------------------------------------
keras.utils.set_random_seed(config.SEMILLA)


# --------------------------------------------------------------------------
# 2) Arquitectura del modelo (dos entradas)
# --------------------------------------------------------------------------
def construir_modelo(ventana: int, n_features: int, n_cal: int) -> keras.Model:
    # Entrada 1: la secuencia histórica (ventas + calendario de cada día)
    entrada_seq = keras.Input(shape=(ventana, n_features), name="secuencia")
    x = layers.LSTM(64, return_sequences=True)(entrada_seq)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)

    # Entrada 2: el calendario del día que se quiere predecir
    entrada_cal = keras.Input(shape=(n_cal,), name="calendario")
    c = layers.Dense(16, activation="relu")(entrada_cal)

    # Unión de ambas ramas
    z = layers.Concatenate()([x, c])
    z = layers.Dropout(0.2)(z)
    z = layers.Dense(16, activation="relu")(z)
    salida = layers.Dense(1)(z)

    modelo = keras.Model([entrada_seq, entrada_cal], salida, name="RNN_LSTM_ventas")
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return modelo


# --------------------------------------------------------------------------
# 3) Métricas de evaluación
# --------------------------------------------------------------------------
def calcular_metricas(real: np.ndarray, pred: np.ndarray) -> dict:
    real = real.flatten()
    pred = pred.flatten()
    mae = float(np.mean(np.abs(real - pred)))
    rmse = float(np.sqrt(np.mean((real - pred) ** 2)))
    mask = real != 0
    mape = float(np.mean(np.abs((real[mask] - pred[mask]) / real[mask])) * 100)
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "MAPE_%": round(mape, 2)}


# --------------------------------------------------------------------------
# 4) Gráficas
# --------------------------------------------------------------------------
def graficar_serie(serie):
    plt.figure(figsize=(11, 4))
    plt.plot(serie["fecha"], serie["ventas"], color="#1f77b4", linewidth=0.7)
    plt.title(f"Ventas diarias históricas — Tienda {config.TIENDA}, Producto {config.PRODUCTO}")
    plt.xlabel("Fecha"); plt.ylabel("Unidades vendidas")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(config.DIR_RESULTADOS / "serie_historica.png", dpi=130)
    plt.close()


def graficar_perdida(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="Entrenamiento")
    plt.plot(history.history["val_loss"], label="Validación")
    plt.title("Curva de pérdida (MSE) durante el entrenamiento")
    plt.xlabel("Época"); plt.ylabel("Pérdida (MSE, escala normalizada)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(config.DIR_RESULTADOS / "curva_perdida.png", dpi=130)
    plt.close()


def graficar_pred_vs_real(fechas, real, pred):
    plt.figure(figsize=(11, 4))
    plt.plot(fechas, real, label="Ventas reales", color="#1f77b4", linewidth=1.2)
    plt.plot(fechas, pred, label="Predicción RNN", color="#d62728",
             linewidth=1.2, linestyle="--")
    plt.title("Predicción vs. realidad en el conjunto de prueba")
    plt.xlabel("Fecha"); plt.ylabel("Unidades vendidas")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(config.DIR_RESULTADOS / "pred_vs_real.png", dpi=130)
    plt.close()


def graficar_pronostico(serie, valor_pred, fecha_pred):
    ultimos = serie.tail(60)
    plt.figure(figsize=(10, 4))
    plt.plot(ultimos["fecha"], ultimos["ventas"], marker=".",
             label="Ventas reales (últimos 60 días)", color="#1f77b4")
    plt.scatter([fecha_pred], [valor_pred], color="#d62728", s=90, zorder=5,
                label=f"Pronóstico día siguiente = {valor_pred:.1f}")
    plt.title("Pronóstico de ventas para el día siguiente")
    plt.xlabel("Fecha"); plt.ylabel("Unidades vendidas")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(config.DIR_RESULTADOS / "pronostico_siguiente_dia.png", dpi=130)
    plt.close()


# --------------------------------------------------------------------------
# 5) Programa principal
# --------------------------------------------------------------------------
def main():
    config.DIR_MODELO.mkdir(parents=True, exist_ok=True)
    config.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    print(f">> Preparando datos (Tienda {config.TIENDA}, Producto {config.PRODUCTO})...")
    d = preparar_datos(config.TIENDA, config.PRODUCTO, config.VENTANA, config.DIAS_TEST)
    serie = d["serie"]; scaler = d["scaler"]
    n_feat = d["n_features"]; n_cal = d["n_calendario"]
    Xs_tr, Xc_tr, y_tr = d["X_seq_train"], d["X_cal_train"], d["y_train"]
    Xs_te, Xc_te, y_te = d["X_seq_test"], d["X_cal_test"], d["y_test"]
    print(f"   Total de días: {len(serie)} | ventanas train: {len(y_tr)} | test: {len(y_te)}")
    print(f"   Variables por día en la secuencia: {n_feat} (ventas + calendario)")

    graficar_serie(serie)

    # Validación cronológica: el tramo más reciente del entrenamiento
    n_val = int(len(y_tr) * config.FRAC_VALIDACION)
    Xs_v, Xc_v, y_v = Xs_tr[-n_val:], Xc_tr[-n_val:], y_tr[-n_val:]
    Xs_t, Xc_t, y_t = Xs_tr[:-n_val], Xc_tr[:-n_val], y_tr[:-n_val]

    print(">> Construyendo modelo LSTM de dos entradas...")
    modelo = construir_modelo(config.VENTANA, n_feat, n_cal)
    modelo.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config.PACIENCIA,
            restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]

    print(">> Entrenando...")
    history = modelo.fit(
        [Xs_t, Xc_t], y_t,
        validation_data=([Xs_v, Xc_v], y_v),
        epochs=config.EPOCAS,
        batch_size=config.BATCH,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    graficar_perdida(history)

    # --- Evaluación en el conjunto de prueba (des-normalizando) ---
    print(">> Evaluando en el conjunto de prueba...")
    pred_esc = modelo.predict([Xs_te, Xc_te], verbose=0)
    pred_real = scaler.inverse_transform(pred_esc)
    y_test_real = scaler.inverse_transform(y_te)

    metricas = calcular_metricas(y_test_real, pred_real)
    print("   Métricas test:", metricas)
    graficar_pred_vs_real(d["fechas_test"], y_test_real.flatten(), pred_real.flatten())

    # --- Pronóstico del día siguiente al último dato disponible ---
    ventas = serie["ventas"].values.astype("float32").reshape(-1, 1)
    cal = caracteristicas_calendario(serie["fecha"].values)
    F_full = np.concatenate([scaler.transform(ventas), cal], axis=1)
    ultima_seq = F_full[-config.VENTANA:].reshape(1, config.VENTANA, n_feat)
    fecha_siguiente = serie["fecha"].values[-1] + np.timedelta64(1, "D")
    cal_siguiente = caracteristicas_calendario([fecha_siguiente])      # (1, 4)
    pron_esc = modelo.predict([ultima_seq, cal_siguiente], verbose=0)
    pronostico = float(scaler.inverse_transform(pron_esc)[0, 0])
    print(f"   Pronóstico para {np.datetime_as_string(fecha_siguiente, unit='D')}: {pronostico:.2f} unidades")
    graficar_pronostico(serie, pronostico, fecha_siguiente)

    # --- Guardar todo ---
    print(">> Guardando modelo, scaler y métricas...")
    modelo.save(config.RUTA_MODELO)
    joblib.dump(scaler, config.RUTA_SCALER)

    info = {
        "tienda": config.TIENDA,
        "producto": config.PRODUCTO,
        "ventana_dias": config.VENTANA,
        "dias_test": config.DIAS_TEST,
        "n_features": n_feat,
        "n_calendario": n_cal,
        "epocas_config": config.EPOCAS,
        "epocas_realizadas": len(history.history["loss"]),
        "total_parametros": int(modelo.count_params()),
    }
    config.RUTA_INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    resultado = {
        **info,
        "metricas_test": metricas,
        "fecha_ultimo_dato": np.datetime_as_string(serie["fecha"].values[-1], unit="D"),
        "fecha_pronostico": np.datetime_as_string(fecha_siguiente, unit="D"),
        "pronostico_unidades": round(pronostico, 2),
        "venta_promedio_historica": round(float(serie["ventas"].mean()), 2),
    }
    config.RUTA_METRICAS.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n>> LISTO. Revisa las carpetas 'modelo' y 'resultados'.")


if __name__ == "__main__":
    main()
