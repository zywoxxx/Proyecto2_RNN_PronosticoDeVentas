# -*- coding: utf-8 -*-
"""
predecir.py
-----------
Carga el modelo ya entrenado y predice las ventas del DÍA SIGUIENTE
al último dato disponible, para el mismo producto con el que se entrenó.

Uso:
    python predecir.py
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np

import keras

import config
from datos import cargar_serie, caracteristicas_calendario


def main():
    if not config.RUTA_MODELO.exists():
        raise SystemExit("No existe el modelo. Ejecuta primero:  python entrenar.py")

    # Recuperamos con qué producto/ventana se entrenó.
    info = json.loads(config.RUTA_INFO.read_text(encoding="utf-8"))
    tienda, producto, ventana = info["tienda"], info["producto"], info["ventana_dias"]
    n_feat = info["n_features"]

    modelo = keras.models.load_model(config.RUTA_MODELO)
    scaler = joblib.load(config.RUTA_SCALER)

    # Tomamos los últimos `ventana` días reales del producto.
    serie = cargar_serie(tienda, producto)
    ventas = serie["ventas"].values.astype("float32").reshape(-1, 1)
    cal = caracteristicas_calendario(serie["fecha"].values)

    # Entrada 1: secuencia (ventas normalizadas + calendario) de los últimos días.
    F_full = np.concatenate([scaler.transform(ventas), cal], axis=1)
    ultima_seq = F_full[-ventana:].reshape(1, ventana, n_feat)

    # Entrada 2: calendario del día que vamos a predecir.
    fecha_ultima = serie["fecha"].values[-1]            # numpy datetime64
    fecha_siguiente = fecha_ultima + np.timedelta64(1, "D")
    cal_siguiente = caracteristicas_calendario([fecha_siguiente])

    # Predicción y des-normalización.
    pred_esc = modelo.predict([ultima_seq, cal_siguiente], verbose=0)
    pronostico = float(scaler.inverse_transform(pred_esc)[0, 0])

    print("=" * 55)
    print(f"  Producto: tienda {tienda}, item {producto}")
    print(f"  Último dato:   {np.datetime_as_string(fecha_ultima, unit='D')}"
          f"  ->  {int(ventas[-1, 0])} unidades")
    print(f"  Pronóstico para {np.datetime_as_string(fecha_siguiente, unit='D')}: "
          f"{pronostico:.2f} unidades  (~{round(pronostico)} uds)")
    print("=" * 55)


if __name__ == "__main__":
    main()
