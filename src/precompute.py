# -*- coding: utf-8 -*-
"""
precompute.py
-------------
Pre-entrena el modelo LSTM para TODAS las combinaciones de tienda (1-10) y
producto (1-50) y guarda los resultados en `resultados/cache/`. Así la interfaz
web no necesita un botón de "entrenar": simplemente lee el resultado ya calculado
y muestra el pronóstico al instante.

- El CSV se carga UNA sola vez en memoria (no 500 veces).
- Es RESUMABLE: si un producto ya tiene su archivo de caché, se omite.
- Guarda por combo: métricas, predicción vs. real del último año, pronóstico del
  día siguiente y la curva de pérdida.

Uso:
    python src/precompute.py
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import time

import numpy as np
import pandas as pd

import config
import nucleo

DIR_CACHE = config.DIR_RESULTADOS / "cache"
VENTANA = 30
EPOCAS = 60
BATCH = 128
TIENDAS = range(1, 11)
PRODUCTOS = range(1, 51)


def guardar_combo(ruta, t, p, r):
    payload = {
        "tienda": t, "producto": p, "ventana": VENTANA,
        "metricas": r["metricas"],
        "pronostico": r["pronostico"],
        "fecha_pronostico": r["fecha_pronostico"],
        "fecha_ultimo_dato": r["fecha_ultimo_dato"],
        "ultima_venta": r["ultima_venta"],
        "promedio_historico": r["promedio_historico"],
        "epocas_realizadas": r["epocas_realizadas"],
        "total_parametros": r["total_parametros"],
        "y_test_real": [round(float(x), 2) for x in r["y_test_real"]],
        "pred_real": [round(float(x), 2) for x in r["pred_real"]],
        "history_loss": [round(float(x), 5) for x in r["history"]["loss"]],
        "history_val_loss": [round(float(x), 5) for x in r["history"]["val_loss"]],
    }
    ruta.write_text(json.dumps(payload), encoding="utf-8")


def main():
    DIR_CACHE.mkdir(parents=True, exist_ok=True)
    print(">> Cargando CSV ...", flush=True)
    df = pd.read_csv(config.RUTA_DATOS, parse_dates=["date"])
    print(f">> CSV cargado: {len(df):,} filas", flush=True)

    combos = [(t, p) for t in TIENDAS for p in PRODUCTOS]
    total = len(combos)
    t_ini = time.time()
    hechos = 0
    nuevos = 0

    for i, (t, p) in enumerate(combos, 1):
        ruta = DIR_CACHE / f"t{t}_p{p}.json"
        if ruta.exists():
            hechos += 1
            continue

        r = nucleo.entrenar_serie(t, p, ventana=VENTANA, epocas=EPOCAS,
                                  df=df, batch=BATCH)

        # Las fechas de prueba son iguales para todas las series: se guardan 1 vez.
        meta = DIR_CACHE / "_fechas_test.json"
        if not meta.exists():
            fechas = [np.datetime_as_string(x, unit="D") for x in r["fechas_test"]]
            meta.write_text(json.dumps(fechas), encoding="utf-8")

        guardar_combo(ruta, t, p, r)
        hechos += 1
        nuevos += 1

        transcurrido = time.time() - t_ini
        ritmo = transcurrido / nuevos
        faltan = total - i
        eta_min = (faltan * ritmo) / 60.0
        print(f"[{i:3d}/{total}] t{t} p{p}  "
              f"MAE={r['metricas']['MAE']:.2f}  MAPE={r['metricas']['MAPE_%']:.1f}%  "
              f"({transcurrido/60:.1f} min usados, ETA {eta_min:.1f} min)", flush=True)

    # Resumen global (promedios) para el documento.
    maes, rmses, mapes = [], [], []
    for ruta in DIR_CACHE.glob("t*_p*.json"):
        d = json.loads(ruta.read_text(encoding="utf-8"))
        maes.append(d["metricas"]["MAE"])
        rmses.append(d["metricas"]["RMSE"])
        mapes.append(d["metricas"]["MAPE_%"])
    resumen = {
        "combinaciones": len(maes),
        "MAE_promedio": round(float(np.mean(maes)), 3),
        "RMSE_promedio": round(float(np.mean(rmses)), 3),
        "MAPE_promedio": round(float(np.mean(mapes)), 2),
        "MAE_mejor": round(float(np.min(maes)), 3),
        "MAPE_mejor": round(float(np.min(mapes)), 2),
        "ventana": VENTANA, "epocas": EPOCAS, "batch": BATCH,
    }
    (DIR_CACHE / "_resumen.json").write_text(
        json.dumps(resumen, indent=2), encoding="utf-8")

    print(f"\n>> LISTO. {hechos}/{total} combos en caché "
          f"({nuevos} nuevos esta vez) en {(time.time()-t_ini)/60:.1f} min.")
    print(f">> Resumen: {resumen}")


if __name__ == "__main__":
    main()
