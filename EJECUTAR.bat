@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set TF_CPP_MIN_LOG_LEVEL=2
set TF_ENABLE_ONEDNN_OPTS=0

echo ============================================================
echo    PROYECTO RNN - Pronostico de ventas del dia siguiente
echo ============================================================
echo.

if not exist "modelo\modelo_lstm.keras" (
    echo No se encontro el modelo entrenado.
    echo Entrenando por primera vez, espera un momento...
    echo.
    ".venv\Scripts\python.exe" "src\entrenar.py"
    echo.
)

".venv\Scripts\python.exe" "src\predecir.py"

echo.
echo ============================================================
echo  Cierra esta ventana cuando termines de leer el resultado.
echo ============================================================
pause
