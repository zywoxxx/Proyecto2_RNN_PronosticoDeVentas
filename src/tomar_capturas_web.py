# -*- coding: utf-8 -*-
"""
tomar_capturas_web.py
---------------------
Toma capturas REALES de la interfaz web (Streamlit) usando un navegador
Chromium headless (Playwright). El servidor debe estar corriendo en
http://localhost:8501.

Genera en `capturas/`:
  - web_inicio.png         panel completo (tienda 1, producto 1)
  - web_pronostico.png     parte superior: el pronóstico y la confiabilidad
  - web_grafica_pron.png   gráfica de tendencia + punto pronosticado
  - web_comparacion.png    gráfica predicción vs. realidad (año de prueba)
  - web_producto2.png      panel completo de otro producto (tienda 3, prod 25)

Uso:
    python src/tomar_capturas_web.py
"""

import os
import sys
import time

from playwright.sync_api import sync_playwright

BASE = "http://localhost:8501"
DIR_CAP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "capturas")
os.makedirs(DIR_CAP, exist_ok=True)


def esperar_panel(page):
    """Espera a que el panel y sus gráficas terminen de renderizarse."""
    page.wait_for_selector("text=Pronóstico para", timeout=45000)
    # Esperar a que existan las dos gráficas de Plotly
    page.wait_for_function(
        "document.querySelectorAll('.js-plotly-plot').length >= 2",
        timeout=45000)
    page.wait_for_load_state("networkidle")
    time.sleep(2.5)  # margen para animaciones de Plotly


def cap(page, url, archivo, full=True, alto_recorte=None):
    page.goto(url, wait_until="domcontentloaded")
    esperar_panel(page)
    ruta = os.path.join(DIR_CAP, archivo)
    if alto_recorte:
        page.screenshot(path=ruta, clip={"x": 0, "y": 0,
                                         "width": page.viewport_size["width"],
                                         "height": alto_recorte})
    else:
        page.screenshot(path=ruta, full_page=full)
    print(">> guardada", ruta)


def cap_grafica(page, indice, archivo):
    graficas = page.locator(".js-plotly-plot")
    graficas.nth(indice).scroll_into_view_if_needed()
    time.sleep(0.8)
    ruta = os.path.join(DIR_CAP, archivo)
    graficas.nth(indice).screenshot(path=ruta)
    print(">> guardada", ruta)


def main():
    with sync_playwright() as p:
        navegador = p.chromium.launch(headless=True)
        page = navegador.new_page(viewport={"width": 1500, "height": 950},
                                  device_scale_factor=2)

        # 1) Panel completo (tienda 1, producto 1)
        cap(page, f"{BASE}/?tienda=1&producto=1", "web_inicio.png", full=True)

        # 2) Parte superior (pronóstico + confiabilidad) — recorte de la vista
        cap(page, f"{BASE}/?tienda=1&producto=1", "web_pronostico.png",
            full=False, alto_recorte=560)

        # 3) y 4) Gráficas individuales (ya en la página actual)
        cap_grafica(page, 0, "web_grafica_pron.png")
        cap_grafica(page, 1, "web_comparacion.png")

        # 5) Otro producto (mayor volumen), panel completo
        cap(page, f"{BASE}/?tienda=1&producto=38", "web_producto2.png", full=True)

        navegador.close()
    print(">> Capturas web completadas.")


if __name__ == "__main__":
    main()
