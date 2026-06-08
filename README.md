# Proyecto RNN — Pronóstico de ventas diarias con LSTM

Modelo de **Red Neuronal Recurrente (LSTM)** que predice **cuántas unidades de un
producto se venderán al día siguiente**, a partir de su historial de ventas.

- **Datos:** `P:\downl2\train.csv` (dataset *Store Item Demand Forecasting*: 10 tiendas
  × 50 productos × 5 años de ventas diarias, 913,000 registros).
- **Producto analizado por defecto:** tienda 1, producto 1 (1,826 días).
- **Resultado (tienda 1, producto 1):** MAE ≈ 4.2 uds · RMSE ≈ 5.3 uds · MAPE ≈ 20%.
  Pronóstico para 2018-01-01 ≈ **12 unidades**.
- **Modelo pre-entrenado para los 500 productos** (10 tiendas × 50 productos): la
  interfaz web muestra el pronóstico al instante, sin entrenar en vivo.

## Interfaz web (panel de predicciones)

Panel estilo *dashboard* hecho con **Streamlit + Plotly**. Eliges tienda y
producto en la barra lateral y ves al instante: el pronóstico del día siguiente,
qué tan confiable es (precisión, error típico) y la comparación predicción vs.
realidad de todo el año de prueba. **No tiene botón de entrenar**: los 500
productos ya están entrenados (caché en `resultados/cache/`).

```powershell
# Lanzar la interfaz web (doble clic o terminal)
EJECUTAR_WEB.bat
# o:  .venv\Scripts\python.exe -m streamlit run src\app.py
```
Luego abre <http://localhost:8501>. Puedes enlazar un producto directo con
`?tienda=3&producto=25` en la URL.

> La primera vez (o para reentrenar todo) genera el caché con:
> `.venv\Scripts\python.exe src\precompute.py`  (≈ 90 min para los 500 productos).

## Estructura

```
ProyectoRNN/
├─ src/
│  ├─ config.py        # rutas e hiperparámetros (cambia aquí TIENDA/PRODUCTO)
│  ├─ datos.py         # carga, normalización y ventanas deslizantes
│  ├─ entrenar.py      # ENTRENA el modelo de un producto, evalúa y grafica
│  ├─ nucleo.py        # lógica de entrenamiento/evaluación reutilizable
│  ├─ precompute.py    # PRE-ENTRENA los 500 productos → resultados/cache/
│  ├─ app.py           # INTERFAZ WEB de predicciones (Streamlit)
│  ├─ predecir.py      # carga el modelo y predice el día siguiente (consola)
│  ├─ generar_memoria.py    # genera la Memoria del Proyecto (formato UV)
│  ├─ generar_pdf.py        # genera el informe técnico extenso
│  ├─ generar_capturas.py   # capturas de código/terminal
│  └─ tomar_capturas_web.py # capturas reales de la web (Playwright)
├─ modelo/             # modelo entrenado (.keras), scaler e info
├─ resultados/         # gráficas (.png), métricas y cache/ (500 productos)
├─ capturas/           # capturas PNG (web_*.png y demás) usadas en el PDF
├─ .streamlit/         # tema oscuro de la interfaz web
├─ .venv/              # entorno Python 3.12 (creado con uv)
├─ EJECUTAR_WEB.bat    # lanza la interfaz web
├─ EJECUTAR.bat        # entrena (si hace falta) y predice
├─ requirements.txt
├─ Proyecto2_RNN_PronosticoDeVentas.pdf  # Memoria del Proyecto (formato UV)
├─ ProyectoRNN_Explicacion.pdf           # informe técnico extenso
└─ README.md
```

## Cómo ejecutarlo

El entorno ya está creado en `.venv` con **Python 3.12 + TensorFlow/Keras**.
Desde una terminal en `P:\ProyectoRNN`:

```powershell
# 1) Activar el entorno
.venv\Scripts\activate

# 2) Entrenar (genera modelo, métricas y gráficas)
python src\entrenar.py

# 3) Predecir las ventas del día siguiente
python src\predecir.py

# 4) (Opcional) Regenerar las capturas del proyecto
python src\generar_capturas.py

# 5) Regenerar el PDF (incluye el Anexo A con las capturas)
python src\generar_pdf.py
```

> Si `activate` no funciona, puedes invocar el intérprete directamente:
> `.venv\Scripts\python.exe src\entrenar.py`

## Predecir otro producto / tienda

Edita `src/config.py`, cambia `TIENDA` y `PRODUCTO`, y vuelve a ejecutar
`python src\entrenar.py`.

## Recrear el entorno desde cero (si hiciera falta)

```powershell
pip install uv
uv python install 3.12
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

## Docker

La imagen de la **interfaz web** está publicada en Docker Hub:
**`zywxx/proyecto2-rnn`** (https://hub.docker.com/r/zywxx/proyecto2-rnn).
Es ligera (~880 MB, sin TensorFlow) porque la web solo lee los resultados ya
pre-entrenados.

```powershell
# Descargar y ejecutar la interfaz web; luego abre http://localhost:8501
docker run --rm -p 8501:8501 zywxx/proyecto2-rnn

# Construir la imagen localmente
docker build -t zywxx/proyecto2-rnn .
```

> Versión de **consola** (incluye TensorFlow, para predecir/reentrenar por
> terminal): se construye con `Dockerfile.consola`:
> ```powershell
> docker build -f Dockerfile.consola -t zywxx/proyecto2-rnn:consola .
> docker run --rm zywxx/proyecto2-rnn:consola              # predice el día siguiente
> docker run --rm zywxx/proyecto2-rnn:consola python src/entrenar.py
> ```

## Cómo funciona (resumen)

1. Se toma la serie diaria de ventas de un producto y se normaliza a [0, 1].
2. Con una **ventana deslizante** de 30 días se crean ejemplos: *"con las ventas de
   los últimos 30 días, predice el día 31"*.
3. Una red **LSTM** aprende los patrones (estacionalidad anual/semanal y tendencia).
4. Se evalúa sobre el último año (datos nunca vistos) con MAE, RMSE y MAPE.
5. Se pronostica el día siguiente al último dato disponible.

Explicación **sencilla y sin tecnicismos** en **`COMO_SE_ENTRENO_EL_MODELO.md`**.
Explicación técnica completa en **`ProyectoRNN_Explicacion.pdf`**.

## Entrenar con otros datos de internet

`src/entrenar_externo.py` descarga un dataset público real (temperaturas mínimas
diarias de Melbourne) y entrena el mismo modelo LSTM sobre él, como demostración de
que la técnica generaliza a cualquier serie de tiempo diaria:

```powershell
.venv\Scripts\python.exe src\entrenar_externo.py
```
