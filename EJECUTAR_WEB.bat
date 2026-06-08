@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set TF_CPP_MIN_LOG_LEVEL=2
set TF_ENABLE_ONEDNN_OPTS=0

echo ============================================================
echo    PROYECTO RNN - Interfaz web (Streamlit)
echo ============================================================
echo.
echo  La aplicacion se abrira en tu navegador:
echo      http://localhost:8501
echo.
echo  Para cerrarla: vuelve a esta ventana y presiona Ctrl+C.
echo ============================================================
echo.

".venv\Scripts\python.exe" -m streamlit run "src\app.py"
pause
