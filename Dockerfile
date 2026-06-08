# Proyecto RNN - Pronóstico de ventas con LSTM
# Imagen lista para predecir el día siguiente (y reentrenar si se desea).
FROM python:3.12-slim

# Variables de entorno: UTF-8, logs limpios de TensorFlow y ruta de datos.
ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    RNN_DATA=/app/data/train.csv

WORKDIR /app

# 1) Instalar dependencias (capa cacheable)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 2) Copiar el código, el modelo ya entrenado y los datos
COPY src/ ./src/
COPY modelo/ ./modelo/
COPY data/ ./data/

# Por defecto: predecir las ventas del día siguiente.
# Para reentrenar:  docker run --rm <imagen> python src/entrenar.py
CMD ["python", "src/predecir.py"]
