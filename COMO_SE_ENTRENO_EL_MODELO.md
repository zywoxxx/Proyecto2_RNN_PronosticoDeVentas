# ¿Cómo se entrenó el modelo? (explicación sencilla, sin tecnicismos)

Esta guía explica, en palabras simples, cómo "aprende" el modelo de este proyecto.
Pensada para presentarla en la revisión aunque no sepas de Inteligencia Artificial.

---

## 1. ¿Qué tiene que adivinar el modelo?

**Cuántas unidades de un producto se venderán mañana.**

Para eso le damos el **historial de ventas**: 5 años de ventas diarias (2013–2017)
de 50 productos en 10 tiendas. Es como tener un cuaderno donde cada día anotamos
"hoy se vendieron 12 unidades del producto 1".

---

## 2. La idea clave: "mira los últimos 30 días y adivina el siguiente"

El modelo no mira todo el historial de golpe. Trabaja con una **ventana de 30 días**:

> "Aquí tienes las ventas de los últimos 30 días. ¿Cuántas crees que se venderán el día 31?"

Vamos deslizando esa ventana por todo el historial y así creamos **miles de
ejercicios** de práctica:
- Días 1–30 → adivina el día 31
- Días 2–31 → adivina el día 32
- Días 3–32 → adivina el día 33
- … y así miles de veces.

Es como estudiar con miles de ejercicios resueltos: el modelo ve la pregunta
(30 días) y la respuesta correcta (el día siguiente), y aprende de cada uno.

---

## 3. ¿Qué es una red neuronal LSTM?

Una **red neuronal** es un programa con muchas "perillas" internas (se llaman
*pesos*) que se van ajustando para acertar mejor. La variante **LSTM** (memoria de
largo plazo) es especial porque **tiene memoria**: recuerda lo que pasó días atrás,
así que entiende **tendencias** (¿va subiendo o bajando?) y **patrones que se
repiten** (los fines de semana se vende más, en diciembre sube, etc.).

En este proyecto el modelo recibe **dos cosas** a la vez:
1. **La secuencia** de los últimos 30 días de ventas.
2. **El calendario** del día que queremos predecir: qué día de la semana es y qué
   mes. Así sabe, por ejemplo, que un sábado de diciembre no es igual que un martes
   de febrero.

> Esto se llama "estacionalidad": las ventas suben y bajan según el día y la época
> del año, y el modelo aprende ese ritmo.

---

## 4. ¿Cómo "aprende" exactamente? (el entrenamiento)

El entrenamiento es **repetir y corregir**, igual que cuando estudias:

1. El modelo ve un ejercicio (30 días) y **da su respuesta** (su predicción).
2. Comparamos su respuesta con la **realidad** y medimos **cuánto se equivocó**
   (a eso se le llama *error* o *pérdida*).
3. El modelo **ajusta sus perillas internas** un poquito para equivocarse menos la
   próxima vez.
4. Se repite con miles de ejercicios, muchas veces (cada vuelta completa se llama
   una **época**).

Con cada vuelta, el error baja y las predicciones mejoran. Es literalmente
"practicar hasta que sale bien".

Detalles que ayudan a que aprenda mejor:
- **Normalización:** las ventas se reescalan al rango 0–1 para que al modelo le
  resulte más fácil aprender (es como pasar todo a la misma "regla").
- **Early Stopping (paro temprano):** si el modelo deja de mejorar, **se detiene
  solo**. Así no "se lo memoriza" (sobreajuste), que sería malo: queremos que
  generalice, no que memorice.

---

## 5. ¿Cómo sabemos que de verdad funciona? (la "prueba")

Hacemos lo mismo que un examen honesto: **estudiar con un material y evaluar con
otro que nunca vio.**

- El modelo **estudia con los primeros 4 años** (2013–2016).
- Lo **evaluamos con el último año (2017)**, que **nunca vio** durante el estudio.

Si acierta en datos nuevos, es que de verdad aprendió y no solo memorizó.

Para medir qué tan bien le fue usamos:
- **MAE:** en promedio, ¿por cuántas unidades se equivoca? (p. ej. ±4 unidades).
- **RMSE:** parecido, pero castiga más los errores grandes.
- **MAPE:** el error en porcentaje (p. ej. 20%).
- **Precisión:** lo mostramos como `100 − MAPE` (p. ej. 80%) para que sea fácil de leer.

En el producto de ejemplo (tienda 1, producto 1) el modelo se equivoca en promedio
**±4 unidades**, lo cual es muy bueno para este tipo de datos.

---

## 6. ¿Por qué no entrena la página web?

Entrenar tarda. Por eso **entrenamos por adelantado los 500 productos** (las 10
tiendas × 50 productos) y guardamos los resultados. Así, cuando en la web eliges un
producto, **la predicción aparece al instante**, sin esperar. La web solo *muestra*
lo ya aprendido.

---

## 7. El modelo también aprende con datos de internet

Para demostrar que el modelo no depende de un solo archivo, el script
`src/entrenar_externo.py` **descarga otro conjunto de datos real de internet**
(temperaturas mínimas diarias de Melbourne, 10 años) y entrena el **mismo modelo**
sobre él. El resultado: predice la temperatura del día siguiente con un error de
solo ~2 °C, capturando el ciclo de las estaciones. Esto prueba que la misma técnica
sirve para cualquier serie de datos diaria.

---

## Resumen en una frase

> El modelo mira las ventas de los últimos 30 días (y sabe qué día del calendario
> es), y tras practicar con miles de ejemplos del pasado, **aprende los patrones y
> predice cuánto se venderá mañana** — y lo comprobamos con un año que nunca vio.
