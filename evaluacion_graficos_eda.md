# Evaluación de gráficas recomendadas frente al problema del proyecto

**Trabajo Integrador** · Universidad del Valle · Maestría en Analítica e Inteligencia de Negocios

---

## Punto de partida

La infografía recoge gráficas generales de ciencia de datos, pero el problema de este
trabajo tiene una naturaleza específica que define cuáles sirven:

- Es **regresión sobre series de tiempo**, no clasificación. La variable objetivo es la
  demanda mensual de cada marca, un valor continuo que se proyecta hacia adelante.
- El modelo de Machine Learning es **XGBoost**, un ensamble de árboles de regresión.
- Se usa **agrupamiento** (k-means) para clasificar las series por perfil estacional.

Con ese criterio, una gráfica es pertinente si responde una pregunta que el problema
efectivamente plantea. Varias de la infografía son excelentes pero pertenecen a otro tipo
de problema.

También conviene distinguir **en qué fase** se usa cada una. Algunas son de análisis
exploratorio; otras solo tienen sentido después de entrenar el modelo, en la fase de
interpretación. Ubicarlas en la fase equivocada es un error que un evaluador detecta.

---

## Resumen

| # | Gráfica | Decisión | Fase |
|---|---|---|---|
| 1 | KDE / prueba de Kolmogorov-Smirnov | **Incorporar, adaptada** | Exploración |
| 2 | SHAP | **Incorporar** | Interpretación del modelo |
| 3 | Curva ROC | Descartar | — |
| 4 | Gráfico QQ | **Incorporar** | Diagnóstico de residuos |
| 5 | Varianza explicada (PCA) | Descartar | — |
| 6 | Curva de codo | **Incorporar** | Exploración |
| 7 | Curva de silueta | **Incorporar** | Exploración |
| 8 | Impureza de Gini frente a entropía | Descartar | — |
| 9 | Compromiso sesgo-varianza | **Incorporar, como curva de validación** | Modelado |
| 10 | Dependencia parcial | **Incorporar** | Interpretación del modelo |
| 11 | Recall frente a precisión | Descartar | — |

Siete de once se incorporan. Cuatro se descartan, todas por la misma razón: corresponden
a problemas de clasificación o de reducción de dimensión que este trabajo no tiene.

---

## Gráficas que se incorporan

### 1. KDE y prueba de Kolmogorov-Smirnov — adaptada

**Qué es.** Compara dos distribuciones. La prueba de Kolmogorov-Smirnov mide la distancia
máxima entre dos funciones de distribución acumulada.

**Para qué sirve aquí.** No para comparar una distribución empírica contra una teórica, que
es el uso de la infografía, sino para detectar **cambio de régimen entre periodos**. El
trabajo ya tomó dos decisiones que dependen de que la serie se comporte distinto en
distintos tramos: la ventana temporal y el tratamiento de la pandemia. Esta prueba las
respalda con un estadístico en lugar de una inspección visual.

**Comparaciones concretas.** La distribución de la demanda mensual antes y después de
2018, y antes y después de 2020. Si la prueba rechaza la igualdad de distribuciones, el
cambio de régimen queda demostrado; si no la rechaza, la serie completa puede usarse sin
reservas, lo que respalda la decisión de trabajar con los 247 meses.

**Decisión.** Incorporar en la fase exploratoria, aplicada sobre la serie en unidades por
marca.

### 2. SHAP

**Qué es.** Descompone cada predicción en la contribución de cada variable explicativa.

**Para qué sirve aquí.** Es la gráfica más valiosa de la lista para este trabajo. El marco
teórico sostiene que la interpretabilidad de XGBoost es una de las razones para elegirlo,
apoyándose en Cook (2023), que insiste en que los tomadores de decisión deben comprender
el pronóstico. SHAP es la evidencia de esa afirmación: muestra si el modelo se apoya en el
rezago de doce meses, en las temporadas respiratorias o en los episodios de 2020 y 2022.

**Advertencia.** No es una gráfica de análisis exploratorio. Requiere un modelo ya
entrenado, por lo que pertenece a la fase de interpretación de resultados.

**Decisión.** Incorporar en la fase de interpretación del modelo de panel global.

### 4. Gráfico QQ

**Qué es.** Compara los cuantiles de una muestra contra los de una distribución teórica,
normalmente la normal.

**Para qué sirve aquí.** Para el **diagnóstico de los residuos** de la línea base. Holt-Winters
y SARIMA suponen errores aproximadamente normales para que sus intervalos de pronóstico
sean válidos. Si los residuos tienen colas pesadas, los intervalos subestiman la
incertidumbre, lo que en un contexto de inventarios significa subestimar el riesgo de
desabastecimiento.

**Advertencia.** Aplicado a la serie original no tiene sentido: una serie con tendencia y
estacionalidad nunca será normal, y eso no es un problema. Se aplica a los residuos.

**Decisión.** Incorporar en el diagnóstico de residuos de la línea base.

### 6. Curva de codo y 7. Curva de silueta

**Qué son.** Dos criterios complementarios para elegir el número de grupos en un
agrupamiento. El codo mide la reducción de la inercia; la silueta mide qué tan bien
separado está cada punto de los grupos vecinos.

**Para qué sirven aquí.** Para corregir una debilidad real del trabajo. La agrupación de
series por perfil estacional se hizo con k = 3 grupos **sin justificación**: el número se
fijó por convención. Un evaluador preguntará por qué tres y no cuatro. Estas dos curvas son
la respuesta.

**Se presentan juntas** porque pueden discrepar: el codo suele ser ambiguo y la silueta
más concluyente. Si ambas apuntan al mismo valor, la elección queda sólida.

**Decisión.** Incorporar ambas en la fase exploratoria, y ajustar el número de grupos según
lo que indiquen.

### 9. Compromiso sesgo-varianza — como curva de validación

**Qué es.** Ilustra cómo el error total tiene un mínimo en una complejidad intermedia del
modelo: muy simple genera sesgo, muy complejo genera varianza.

**Para qué sirve aquí.** El diagrama de la infografía es conceptual y no se construye con
datos. Lo que sí se construye es su versión empírica: la **curva de validación**, que grafica
el error de entrenamiento y el de validación de XGBoost al variar la profundidad de los
árboles o el número de estimadores.

Es pertinente porque el argumento central del trabajo, apoyado en Helmini et al. (2024), es
que la complejidad del modelo debe guardar proporción con los datos disponibles. Con 16
series a nivel de marca, esa curva puede mostrar que XGBoost sobreajusta, lo que
**explicaría con evidencia por qué la línea base supera al Machine Learning** en la
configuración definitiva.

**Decisión.** Incorporar como curva de validación en la fase de modelado.

### 10. Dependencia parcial

**Qué es.** Muestra el efecto marginal de una variable sobre la predicción, promediando el
resto.

**Para qué sirve aquí.** Complementa a SHAP con una lectura más directa para el negocio: cómo
cambia la demanda proyectada según el mes del año, o según el nivel del rezago de doce
meses. La versión bidimensional permite ver la interacción entre temporada respiratoria y
nivel previo de demanda.

**Advertencia.** Igual que SHAP, requiere el modelo entrenado.

**Decisión.** Incorporar en la fase de interpretación, limitada a las variables con mayor
contribución según SHAP, para no saturar el documento.

---

## Gráficas que se descartan

### 3. Curva ROC

**Por qué no.** Evalúa clasificadores binarios: mide la tasa de verdaderos positivos frente
a la de falsos positivos al variar un umbral. El trabajo no clasifica nada; proyecta un
valor continuo. No hay umbral ni clases positivas.

### 5. Varianza explicada acumulada (PCA)

**Por qué no.** El análisis de componentes principales reduce la dimensión cuando hay muchas
variables correlacionadas. Aquí las variables explicativas son pocas, alrededor de veinte,
y cada una tiene un significado concreto: un rezago, una temporada, un episodio.

Aplicar PCA las convertiría en combinaciones lineales sin interpretación directa, lo que
**destruiría justamente el argumento de interpretabilidad** que el trabajo usa para
justificar XGBoost. Sería contraproducente, no solo innecesario.

### 8. Impureza de Gini frente a entropía

**Por qué no.** Son criterios de partición para árboles de **clasificación**. XGBoost en
regresión no los usa: minimiza el error cuadrático. Incluir esta gráfica sugeriría una
confusión sobre cómo funciona el modelo, que un evaluador técnico notaría de inmediato.

**Cuidado con una confusión de nombres.** El trabajo sí reporta un **índice de Gini**, pero es
otro concepto: mide la concentración del valor entre las series del panel, 0,90. Comparten
el nombre y nada más. Conviene que el documento lo aclare la primera vez que lo menciona.

### 11. Recall frente a precisión

**Por qué no.** Igual que la curva ROC, evalúa clasificadores. Las métricas de este trabajo
son MAPE, RMSE y MAE, propias de regresión.

---

## Gráficas que faltan en la infografía

La lista omite varias que en series de tiempo son más importantes que cualquiera de las
descartadas. El trabajo ya tiene algunas y le faltan otras.

| Gráfica | Estado |
|---|---|
| Descomposición STL en tendencia, estacionalidad y residuo | Ya incorporada |
| Autocorrelación y autocorrelación parcial | Ya incorporada |
| Índice estacional por mes | Ya incorporado |
| Pronóstico frente a valor real, con intervalos | **Falta**, y es la más importante de la fase de resultados |
| Error por horizonte de pronóstico | **Falta**. Muestra cómo crece el error del mes 1 al 6 |
| Residuos a lo largo del tiempo | **Falta**. Revela si el modelo falla en periodos específicos |
| Brecha entre colocación y evacuación por marca | **Falta** en el informe, aunque el cálculo ya existe |

La primera de ellas, pronóstico contra real con intervalos, es probablemente la gráfica que
más va a mirar el jurado. Es la que permite ver con los ojos si el modelo funciona.

---

## Orden sugerido de incorporación

1. **Codo y silueta.** Corrigen una debilidad existente y son rápidas.
2. **Pronóstico frente a real y error por horizonte.** Son las centrales de la fase de resultados.
3. **Curva de validación.** Explica por qué la línea base gana en la configuración definitiva.
4. **SHAP y dependencia parcial.** Sustentan el argumento de interpretabilidad.
5. **QQ de residuos y Kolmogorov-Smirnov.** Completan el diagnóstico.
