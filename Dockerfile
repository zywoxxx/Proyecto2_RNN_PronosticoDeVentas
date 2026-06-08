# Proyecto RNN - Interfaz web de Pronóstico de Ventas (LSTM)
# Imagen que sirve el panel de predicciones (Streamlit) en el navegador.
# La app lee los resultados ya pre-entrenados (resultados/cache), por lo que
# NO requiere TensorFlow: la imagen es ligera y arranca rápido.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    RNN_DATA=/app/data/train.csv \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# 1) Dependencias (capa cacheable). No incluye TensorFlow.
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

# 2) Código, datos, resultados pre-calculados y tema de la interfaz
COPY src/ ./src/
COPY data/ ./data/
COPY resultados/cache/ ./resultados/cache/
COPY .streamlit/ ./.streamlit/

EXPOSE 8501

# Verificación de salud de la aplicación
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3).read()==b'ok' else 1)"

# Por defecto: lanzar la interfaz web de predicciones.
CMD ["streamlit", "run", "src/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
