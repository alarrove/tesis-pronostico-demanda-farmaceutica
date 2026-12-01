# Bitácora de hallazgos y decisiones metodológicas

**Trabajo Integrador** · Maestría en Analítica e Inteligencia de Negocios · Universidad del Valle
**Autor:** Alejandro Arroyave Velásquez · **Director:** Orlando Joaqui Barandica
**Última actualización:** octubre de 2026

---

## Propósito de este documento

Registrar cada hallazgo surgido durante la ejecución, la decisión tomada frente a él y su
justificación. Cumple tres funciones: alimenta la Sección 6.2 del documento de propuesta, deja
trazabilidad de por qué el trabajo quedó como quedó, y anticipa las preguntas del jurado con la
respuesta ya construida.

Cada decisión se registra con su evidencia. Una decisión sin evidencia es una preferencia, y una
preferencia no se defiende en una sustentación.

---

## Resumen de decisiones

| # | Hallazgo | Decisión | Estado |
|---|---|---|---|
| 1 | Cambio de fuente IQVIA → Nielsen | Se adopta Nielsen; metodología sin cambios estructurales | Cerrada |
| 2 | Taxonomía de canal no corresponde con la interna | Homologación a 6 canales; 4 excluidos por decisión de negocio | Cerrada |
| 3 | Dos niveles de agregación en la misma columna | Se conserva `PRESENTACION UNIF.` | Cerrada |
| 4 | Minimercados y Superetes dejan de reportar en jun-2023 | Se excluyen del universo de modelado | Cerrada |
| 5 | Recodificación del proveedor en 2018 | Ventana de modelado desde ene-2018 | Cerrada |
| 6 | Cobertura parcial del catálogo maestro | Modelado sobre códigos homologados; resto como análisis complementario | Cerrada |
| 7 | Los ceros son estructura de la grilla | Se tratan como venta cero real | Cerrada |
| 8 | Siete meses atípicos en dos episodios opuestos | Variables de intervención, no supresión | Cerrada |
| 9 | Sesgo en la comparación entre modelos | Backtesting de origen móvil con predicción recursiva | Cerrada |
| 10 | El desempeño relativo depende de la estructura del problema | Ver decisiones 12 a 16 | Cerrada |
| 11 | Integración del ERP | Cruce a nivel de marca, 3 marcas comparables | Cerrada |
| 12 | Un segundo archivo Nielsen cubre el mercado bucofaríngeo | Se unifican ambos mercados | Cerrada |
| 13 | Las estrategias comerciales se definen por marca | Nivel de análisis: marca | Cerrada |
| 14 | La maestra une la historia a nivel de marca | Historia completa de 247 meses a nivel de marca | Cerrada |
| 15 | El valor incorpora la inflación | Variable objetivo: unidades | Cerrada |
| 16 | Con tres ventanas el resultado se invierte | Protocolo de seis ventanas | Cerrada |
| 17 | Prophet no opera en el entorno | Holt-Winters como línea base | Reemplazada por la 21 |
| 18 | La curva de validación usaba datos del periodo de evaluación | Validación previa a la evaluación; profundidad 3 por parsimonia | Cerrada |
| 19 | El análisis de sensibilidad usaba tres ventanas | Mismo protocolo que el modelo definitivo | Cerrada |
| 20 | El documento final se publica | Anonimización de marcas, compañía y valores sensibles | Cerrada |
| 21 | La línea base cambiaba de modelo según el equipo | Prophet y Holt-Winters siempre; se concluye contra la más fuerte | Ampliada por la 22 |
| 22 | SARIMA, previsto en la propuesta, no estaba en el protocolo final | SARIMA como tercera línea base | Cerrada |
| 23 | Observación del director: ampliar los modelos de Machine Learning | Random Forest y red neuronal (MLP) junto a XGBoost | Cerrada |
| 24 | Observación del director: mejorar la calidad de las gráficas | Gráficas a ancho de página, exportadas a 300 dpi | Cerrada |
| 25 | La red neuronal ganaba con una sola semilla y perdía con otras | Red evaluada con diez semillas; se reporta su error esperado | Cerrada |

---

## 1. Cambio de la fuente externa de datos

**Hallazgo.** Por prioridad corporativa, la auditoría IQVIA fue reemplazada por el panel Nielsen.

**Decisión.** Se adopta Nielsen. El objetivo general, los objetivos específicos y el ciclo de vida
analítico se conservan.

**Efecto.** Cambia el origen de los datos, el nivel de agregación al que es posible cruzarlos con el
ERP y el cronograma, que se recortó por el reinicio de la fase de acceso a datos.

---

## 2. Homologación de la taxonomía de canal

**Hallazgo.** Nielsen reporta el mercado bajo diez valores que no corresponden uno a uno con la
taxonomía comercial interna de la compañía.

**Evidencia.** Cuatro de los diez valores (Hipermercados, Otros Súper Cadena Grandes, Superetes y
Otros Súper Cadena Pequeñas) concentran el 36,8% de los registros del archivo de origen y carecen de
contraparte definida internamente.

**Decisión.** Se construye una tabla de traducción configurable para los canales con correspondencia
interna. Los cuatro restantes se excluyen por decisión de negocio.

**Justificación.** El modelo proyecta la demanda de los canales con correspondencia comercial
interna, no la totalidad del mercado medido por Nielsen. Se declara como delimitación del universo
de estudio, no como omisión.

**Implementación.** `canales_config.xlsx` y `homologacion_canales.py`. La configuración separa dos
banderas que suelen confundirse: si el canal entra al análisis y si es comparable entre fuentes. Un
canal puede servir para pronosticar sell-out y no servir para el cruce con el ERP.

---

## 3. Dos niveles de agregación en el mismo archivo

**Hallazgo.** La columna `LEVEL` contiene `PRESENTACION UNIF.` (404 códigos) y `SUBMARCA UNIF.`
(201 códigos), sin ningún código en común.

**Evidencia.** `SUBMARCA UNIF.` existe únicamente en junio de 2023; `PRESENTACION UNIF.` cubre la
totalidad del periodo.

**Decisión.** Se conserva exclusivamente `PRESENTACION UNIF.`

**Justificación.** Los dos niveles no son acumulables: sumarlos duplicaría el valor del segmento.
`SUBMARCA UNIF.` no constituye una alternativa real porque no tiene historia.

**Riesgo evitado.** Una suma indiscriminada habría inflado el valor sin generar ningún error visible.

---

## 4. Subcanales que dejan de reportar en junio de 2023

**Hallazgo.** Minimercados y Superetes reportan hasta junio de 2023. Ese mismo mes aparecen los
registros sin homologar.

**Evidencia.** La coincidencia exacta de fecha indica un cambio en el criterio de homologación y no
una desaparición de los canales.

**Decisión.** Se excluyen del universo de modelado.

**Justificación.** Su inclusión introduciría una caída artificial que el modelo interpretaría como
contracción del mercado. Representan el 5,3% del valor previo a esa fecha, por lo que el costo de
excluirlos es bajo frente al riesgo de conservarlos.

**Resultado.** El universo queda conformado por cinco subcanales con historia completa.

---

## 5. Recodificación del proveedor en 2018

**Hallazgo.** El panel modificó su codificación de productos sin reconstruir la historia previa.
Cada reporte conserva el código vigente en el momento de su emisión.

**Evidencia.** De 388 códigos con venta registrada, 285 aparecen únicamente desde 2018, 35 existen
solo antes de esa fecha y apenas 68 cruzan el corte. Ningún código está presente en los 247 meses.

**Decisión.** La ventana de modelado se fija en enero de 2018, con 103 meses continuos. La serie
completa de 247 meses (enero de 2006 a julio de 2026) se conserva y se emplea como análisis de
robustez sobre el agregado, donde la continuidad sí está garantizada.

**Justificación.** Una serie homogénea de 103 meses es preferible a una de 247 con una fractura
estructural en la mitad. La ventana resultante equivale a 8,6 años, cerca del doble de las ventanas
de tres a cinco años empleadas en los estudios revisados, y contiene el ciclo completo de interés:
periodo previo a la pandemia, contracción de 2020, rebote de 2022 y normalización posterior.

**Riesgo declarado.** El recorte de la ventana perjudica más a la línea base estadística que al
modelo de Machine Learning. Medido sobre la serie agregada, Prophet pasa de 5,15% a 7,26% de MAPE al
reducir la historia, mientras XGBoost se mantiene estable. Un jurado podría señalar que la ventana
elegida favorece la conclusión del trabajo.

**Mitigación.** La justificación del corte es la integridad de los datos y es independiente del
resultado obtenido. Adicionalmente se reporta el análisis de robustez sobre los 247 meses del
agregado, donde la línea base mejora, de modo que el efecto de la decisión quede explícito en lugar
de silenciado.

---

## 6. Cobertura parcial del catálogo maestro

**Hallazgo.** Al cruzar los códigos Nielsen del segmento contra la maestra vigente, una porción no
tiene mapeo a marca y subsegmento.

**Decisión.** El universo de modelado se construye sobre los códigos con homologación completa a
marca. Los códigos sin cobertura se conservan identificados y se tratan como análisis complementario
de cobertura.

**Justificación.** La marca es el agrupador común entre Nielsen y el ERP, y los códigos homologados
concentran la mayor parte del valor del segmento. Descartar los no cubiertos impediría estimar el
sesgo que su ausencia introduce.

**Pendiente de verificación.** Si la maestra cubre los códigos anteriores a 2018 y, en tal caso, si
la recodificación vino acompañada de cambios de nomenclatura de marca. Una marca renombrada se mapea
correctamente y aun así parte la serie en dos. Ninguna validación automática detecta esto; requiere
revisión contra volúmenes.

---

## 7. Naturaleza de los ceros

**Hallazgo.** El archivo es una matriz cartesiana completa: todos los códigos por todos los meses,
por ambas variables, por todos los subcanales. El 65% de los registros son cero en los años
iniciales y el 7% en los recientes.

**Decisión.** Los ceros se conservan como venta cero real.

**Justificación.** En el segmento no hay devolución ni evacuación, por lo que un cero representa
ausencia de venta reportada y no un dato faltante. La alternativa, imputarlos, introduciría
información inexistente.

---

## 8. Tratamiento de valores atípicos

**Hallazgo.** Siete meses presentan residuos superiores a tres desviaciones estándar sobre la
descomposición STL, concentrados en dos episodios de dirección opuesta: la contracción del
confinamiento de 2020 y el rebote asociado a la variante ómicron en 2022, este último con z de 7,28.

**Decisión.** La serie se conserva intacta y los episodios se representan mediante variables de
intervención.

**Evidencia que sustenta la decisión.** Se compararon tres estrategias con métricas de backtesting.
La supresión estadística empeora el desempeño de todos los modelos; conservar la serie e incorporar
variables de intervención resulta igual o mejor en todos los casos.

**Justificación.** Suprimir los extremos eliminaría información real del comportamiento del mercado.
Los episodios son identificables y fechables, por lo que pueden representarse como fenómenos en
lugar de borrarse como ruido.

**Limitación declarada.** La ventana de validación no contiene eventos extremos, por lo que esta
comparación no pone a prueba el tratamiento en el escenario donde más importaría.

---

## 9. Sesgo en la comparación entre modelos

**Hallazgo.** La primera comparación entregaba al modelo de Machine Learning el valor real del mes
anterior como variable de rezago, evaluándolo sobre un bloque continuo. El modelo predecía a un paso
con información perfecta, mientras la línea base proyectaba el horizonte completo a ciegas.

**Decisión.** Toda comparación se ejecuta con backtesting de origen móvil, en ventanas del horizonte
declarado en la propuesta, con reajuste de los modelos en cada origen y predicción recursiva, de
modo que el modelo de Machine Learning alimente sus rezagos con sus propias predicciones.

**Justificación.** El esquema anterior no es reproducible en operación, donde el dato del mes
anterior todavía no existe al momento de proyectar. Además, sesgaba la comparación a favor del
modelo de Machine Learning e invalidaba la conclusión del OE5.

**Implementación.** `backtesting_movil.py`.

---

## 10. El desempeño relativo depende de la estructura del problema

**Hallazgo.** Sobre la serie agregada, la línea base estadística supera al modelo de Machine
Learning. Al reestructurar el problema como panel de múltiples series, la relación se invierte.

**Evidencia.** Experimento sobre 38 series que cubren el 90% del valor, tres ventanas de seis meses,
error medido sobre el total del segmento:

| Estrategia | Modelo | MAPE |
|---|---|---|
| Panel global | XGBoost | 5,46% |
| Bottom-up | XGBoost | 6,18% |
| Agregado | XGBoost | 7,88% |
| Bottom-up | Prophet | 9,08% |
| Agregado | Prophet | 9,78% |

El orden dentro de XGBoost muestra que la ventaja no proviene solo de desagregar, sino del
aprendizaje conjunto entre series: un único modelo entrenado sobre todas ellas captura patrones que
ninguna serie individual tiene evidencia suficiente para enseñar. Prophet apenas se beneficia de la
desagregación, porque ajusta cada serie por separado sin transferir información entre ellas.

**Decisión propuesta.** El OE5 especifica que la comparación se realiza sobre el panel desagregado
por marca y no sobre la serie agregada.

**Estado: abierta.** El experimento usó el código de producto como sustituto de la marca. Debe
repetirse con la apertura real, donde habrá menos series pero con mayor volumen y menor ruido.

**Nota de comparabilidad.** Las cifras de este experimento no son comparables con las del
backtesting agregado sobre la serie larga, porque las ventanas de entrenamiento difieren. La lectura
válida es la comparación interna entre estrategias, todas ejecutadas en igualdad de condiciones.

---

## 11. Integración del ERP

**Hallazgo.** Los códigos de producto de Nielsen y del ERP no presentan correspondencia directa.

**Decisión.** El cruce entre sell-in y sell-out se realiza al nivel de marca, agrupador común tras
la homologación.

**Delimitación.** El análisis del desacoplamiento se interpreta a nivel de marca y no permite
atribuir la acumulación de inventario a una presentación específica.

**Condición de validez.** Ambas series deben compararse sobre el mismo universo de canales. Dado que
el análisis de Nielsen se restringe a los canales con correspondencia comercial interna, la
extracción del ERP se filtra al mismo conjunto de clientes. De lo contrario, la diferencia observada
mezclaría desacoplamiento real con diferencia de cobertura entre fuentes, y ambas cosas no pueden
separarse después.

**Estado: abierta.** Pendiente de verificar el nivel de detalle que alcanza la maestra del lado del
ERP. Si baja a código de producto en ambas fuentes, la delimitación anterior desaparece y el OE3
gana granularidad.

---

## Preguntas abiertas

1. ¿La maestra cubre los códigos Nielsen anteriores a 2018? De ello depende que la ventana pueda
   extenderse a nivel de marca.
2. ¿La recodificación vino acompañada de cambios de nomenclatura de marca?
3. ¿Hasta qué nivel de detalle mapea la maestra del lado del ERP?
4. ¿La meta de MAPE inferior al 15% declarada en la justificación sigue siendo apropiada? La
   referencia ingenua ya alcanza 10,26%, por lo que el umbral no discrimina entre modelos.

---

## Archivos de respaldo

| Archivo | Contenido |
|---|---|
| `pipeline_nielsen.py` | Preparación de la serie; decisiones 3, 4, 5 y 7 como parámetros |
| `canales_config.xlsx` | Configuración de canales válidos y equivalencias entre fuentes |
| `homologacion_canales.py` | Aplicación y validación de la homologación de canal |
| `verificacion_consistencia_serie.py` | Diagnóstico de continuidad, taxonomía y cobertura |
| `generar_informe_eda.py` | Informe de análisis exploratorio, reproducible |
| `variables_y_atipicos.py` | Variables explicativas y las tres estrategias de la decisión 8 |
| `backtesting_movil.py` | Comparación de modelos con el esquema de la decisión 9 |
| `experimento_panel.py` | Experimento de la decisión 10 |

---

## 12. Unificación de los mercados de antigripales y bucofaríngeo

**Hallazgo.** El panel de antigripales solo contenía una marca de la compañía comparable con
el ERP, Noraver Gripa, con lo que el OE3 cubría el 27% de la colocación.

**Decisión.** Se incorpora el archivo del mercado bucofaríngeo. Ambos tienen la misma
estructura, los mismos 247 meses y ningún código en común, por lo que se unifican sin riesgo
de doble conteo.

**Resultado.** Las marcas comparables pasan de una a cuatro: Noraver Gripa, Noraver Garganta,
Benzirin Verde y Yodopovidona Bucofaríngeo MK. La cobertura del OE3 sube al 70% de la
colocación. Noraver Garganta resulta ser la marca líder de su mercado, con el 37% del valor.

**Implicación.** El alcance del trabajo pasa del segmento antigripal al respiratorio y
bucofaríngeo. El título y el planteamiento del documento deben reflejarlo.

---

## 13. Nivel de análisis: marca

**Hallazgo.** El trabajo se planteó a nivel de código de producto. Los códigos nacen y se
descontinúan, y la recodificación de 2018 los fractura.

**Decisión.** El trabajo se resuelve a nivel de marca.

**Justificación.** Es un criterio de negocio, independiente de cualquier resultado: las
estrategias comerciales, el presupuesto y la planeación se definen por marca, no por SKU. La
marca es además el único nivel en que el panel y el ERP se cruzan, de modo que es el único en
que el OE3 puede resolverse. La penetración de mercado por SKU es una pregunta distinta, de
surtido y distribución, fuera del alcance.

**Tratamiento del nivel SKU.** Se evalúa con el mismo protocolo y se reporta como análisis
de sensibilidad, para dejar constancia de que la elección no se hizo por el desempeño.

---

## 14. Historia completa a nivel de marca

**Hallazgo.** El catálogo maestro une la codificación anterior y la posterior a 2018. A nivel
de marca, 48 marcas tienen historia continua y concentran el 98,1% del valor homologado.

**Decisión.** A nivel de marca se usa la historia completa, de enero de 2006 a julio de 2026.
El corte en 2018 se conserva solo para el análisis por código.

**Matiz.** La prueba de Kolmogorov-Smirnov rechaza que la dinámica mensual sea igual antes y
después de 2018. La diferencia no está en el crecimiento medio, sino en la volatilidad, que se
duplica desde 2018 y persiste aun excluyendo la pandemia. 2018 y 2019 no se distinguen del
periodo reciente: el régimen actual del mercado empieza en 2018.

**Tratamiento.** La historia completa se usa para estimar el nivel y la estacionalidad, que
son estables. La incertidumbre se calibra con los errores del periodo reciente, mediante
intervalos empíricos derivados del backtesting.

---

## 15. Variable objetivo: unidades

**Hallazgo.** En la ventana de entrenamiento el valor creció 104,8% y el volumen 26,1%; el
precio implícito subió 62,6%. En 2023 el valor creció mientras el volumen cayó.

**Decisión.** El modelo proyecta unidades, no valor.

**Justificación.** El trabajo proyecta demanda. La serie en valor mezcla demanda con política
de precios e inflación, y un modelo entrenado sobre ella aprende principalmente a extrapolar
la inflación.

---

## 16. Protocolo de seis ventanas de evaluación

**Hallazgo.** Con tres ventanas de seis meses, 18 meses de evaluación, la línea base
estadística ganaba a nivel de marca con 4,52% de error. Con seis ventanas, 36 meses, el
resultado se invierte: XGBoost gana con 7,85% frente a 9,97%.

**Evidencia.** Las tres ventanas más recientes reproducen exactamente el resultado anterior,
lo que descarta un error de cálculo. La diferencia está en el periodo evaluado: en la ventana
que inicia en agosto de 2024 la línea base registra 21,7% de error y XGBoost 4,8%.

**Decisión.** Se adopta el protocolo de seis ventanas.

**Justificación.** Una evaluación corta mide el comportamiento en un periodo particular. Una
evaluación que cubre distintos regímenes mide la capacidad del modelo para enfrentarlos, que
es lo que importa en un pronóstico operativo.

---

## 17. Línea base: Holt-Winters

**Hallazgo.** Prophet no opera en el entorno de trabajo: su motor de cálculo requiere
compilación y no tiene soporte estable en la versión de Python disponible.

**Decisión.** La línea base usa Holt-Winters (suavizado exponencial triple). El código
detecta si Prophet está disponible y lo usa en tal caso, dejando constancia de cuál se empleó.

**Justificación.** No es un sustituto de conveniencia: Ribeiro et al. (2022), citados en el
marco teórico, recomiendan Holt-Winters multiplicativo para series de venta farmacéutica con
estacionalidad marcada. Además elimina una dependencia frágil del proyecto.

---

## Conclusión del OE4 y el OE5

A nivel de marca, sobre unidades, con la historia completa y seis ventanas de evaluación,
**XGBoost supera a la línea base**: 7,85% frente a 9,97% de error.

La ventaja proviene de la **consistencia**, no de una superioridad uniforme. XGBoost es mejor
en la mitad de las ventanas; la línea base es muy precisa en los periodos estables. Pero
ante los cambios de nivel la línea base se degrada con fuerza, mientras XGBoost mantiene el
error acotado: su peor ventana registra 13,5% frente a 21,7%. Para planear inventario
importa más evitar el error grande ocasional.

Las variables de historia de la propia serie explican el 90,6% de la contribución del modelo,
según los valores SHAP. El rezago de un mes es la más influyente, lo que explica su capacidad
de reaccionar a los cambios de nivel.

**Advertencia.** El desempeño relativo es sensible al nivel de desagregación, a la ventana, a
la variable objetivo y a la longitud de la evaluación. Por eso la configuración principal se
fijó por criterio de negocio, y las alternativas se reportan como sensibilidad.

---

## Archivos de respaldo de las decisiones 12 a 17

| Archivo | Contenido |
|---|---|
| `pipeline_nielsen.py` | Unificación de mercados y nivel de marca |
| `pipeline_deltain.py` | Colocación con homologación de canal |
| `analisis_gap.py` | Brecha entre colocación y evacuación |
| `linea_base.py` | Holt-Winters con detección de Prophet |
| `modelo_definitivo.py` | Comparación SKU frente a marca, seis ventanas |
| `generar_informe_modelo.py` | Informe de resultados con todas las gráficas |
| `experimento_sensibilidad.py` | Nivel, ventana y variable objetivo |

---

## 18. Selección de la complejidad de XGBoost

**Hallazgo.** La curva de validación reportaba profundidad óptima 3, pero el modelo global usaba
5. Al corregirlo se detectó un problema mayor: la curva validaba sobre los últimos 18 meses, que
caen dentro del periodo de evaluación. El hiperparámetro se estaba eligiendo con datos de prueba.

**Decisión.** La validación se traslada a los 18 meses anteriores a la primera ventana de
evaluación, de febrero de 2022 a julio de 2023. Con esa ventana, desde profundidad 3 el error de
validación varía apenas 0,55 puntos mientras el de entrenamiento cae de 5,5% a 0,6%. Se fija
profundidad 3 por parsimonia: la más simple entre las equivalentes. La configuración vive en una
sola constante, `XGB_GLOBAL`, que leen la evaluación, la curva y SHAP.

**Efecto.** El ganador no cambia. El panel global a nivel de marca pasa de 7,96% a 8,31%; no se
revierte a profundidad 5, porque elegirla por mejorar el backtesting sería ajustar el modelo a
los datos de prueba.

---

## 19. Protocolo único para el análisis de sensibilidad

**Hallazgo.** El análisis de sensibilidad usaba tres ventanas de evaluación, el protocolo que se
había descartado, y no incluía la configuración definitiva.

**Decisión.** El protocolo se define en `experimento_sensibilidad.py` y `modelo_definitivo.py`
lo importa, de modo que no pueden desalinearse. El diseño parte de la configuración definitiva y
cambia un solo factor a la vez.

**Resultado.** Con el protocolo completo, XGBoost supera a la línea base en las cinco
configuraciones evaluadas. Las filas coincidentes reproducen exactamente las cifras del modelo
definitivo. La configuración definitiva es la que da el error más alto de las cinco, 7,85% frente
a un rango de 6,49% a 7,85%, lo que descarta que se haya elegido por resultado.

**Implicación.** Las inversiones de resultado observadas durante el trabajo se explican por el
protocolo corto de tres ventanas, no por inestabilidad de la conclusión.

---

## 20. Anonimización de los resultados

**Hallazgo.** El documento final es académico y se publica. Los resultados incluyen nombres de
marcas, el nombre de la compañía y niveles absolutos de unidades y valor.

**Decisión.** Acordada con el director: las marcas se presentan como Marca A, Marca B y
siguientes; la compañía, como una farmacéutica colombiana; no aparecen códigos internos de
producto ni de subcanal; los niveles absolutos se expresan como índice, base 100 = primer año; no
se reportan participaciones de mercado de marcas propias. Se conservan el nombre de Nielsen, los
de los mercados y los de los canales, por ser públicos o genéricos.

**Justificación.** Ocultar el nombre no basta. Una participación líder o un volumen absoluto
identifican a una marca aunque tenga alias. Las métricas relativas, como el MAPE, las variaciones,
las razones y las correlaciones, sostienen todas las conclusiones sin revelar el tamaño del negocio.

**Implementación.** Las reglas viven en `anonimizacion.py` y todos los informes las aplican de
origen. El orden de los alias es alfabético sobre el nombre real, para que la letra no revele el
tamaño. La correspondencia se guarda en `salidas/privado/mapa_anonimizacion.csv`, de uso interno,
que no se adjunta al documento.

---

## 21. Dos líneas base, y la conclusión contra la más fuerte

**Hallazgo.** La decisión 17 adoptó Holt-Winters porque Prophet no funcionaba en el entorno de
trabajo. Para no detener la ejecución, el código cambiaba a Holt-Winters automáticamente cuando no
encontraba Prophet. Al instalar el proyecto en un entorno con Python 3.12, Prophet empezó a
funcionar y el código pasó a usarlo sin que nadie lo decidiera. La línea base dependía del equipo
en que se ejecutaba.

**Evidencia.** Prophet resultó una línea base bastante más fuerte. A nivel de marca, su versión
agregada registra 7,92% de error, frente a 10,20% de Holt-Winters, y queda empatada con el mejor
XGBoost, 7,93%. En el análisis de sensibilidad, la línea base más fuerte no es la misma en todas
las configuraciones: en algunas lo es Prophet y en otras Holt-Winters.

**Decisión.** Ambas líneas base se evalúan siempre, por nombre, en todas las configuraciones. La
conclusión del OE5 se establece contra la más fuerte de las dos en cada caso. Si Prophet no está
disponible, la ejecución se detiene con instrucciones para instalarlo; ya no se sustituye por otro
modelo. Una diferencia de MAPE menor a 0,25 puntos se declara empate técnico, porque el propio
XGBoost varía algunas décimas entre equipos y versiones de las librerías.

**Justificación.** La propuesta aprobada preveía SARIMA o Prophet como línea base; Holt-Winters
entró solo por una limitación del entorno. Elegir ahora la línea base que más favorece al Machine
Learning sería el mismo sesgo que este trabajo ha evitado en cada decisión. Compararse contra la más
fuerte es la única forma de que la conclusión no dependa de la elección del rival.

**Efecto.** La conclusión del OE5 pasa de "XGBoost supera a la línea base" a una más matizada, que
se precisa en el documento final con las cifras de la corrida definitiva.

---

## 22. SARIMA como tercera línea base

**Hallazgo.** La propuesta aprobada preveía SARIMA o Prophet como línea base, y en la fase
exploratoria SARIMA fue el mejor modelo de todos. Sin embargo, el protocolo final de seis ventanas
solo evaluaba Prophet y Holt-Winters. El informe de avance enviado al director afirmaba que SARIMA
se había evaluado con ese protocolo, lo que no era exacto.

**Decisión.** SARIMA(1,1,1)(1,1,1)12 se incorpora como tercera línea base, con la misma
especificación de la fase exploratoria, sobre la serie total y marca por marca. Si el ajuste no
converge en una serie individual, se usa el mismo mes del año anterior y el número de casos se
reporta en cada corrida. El documento final corrige lo dicho en el informe de avance.

**Justificación.** Con la regla de la decisión 21, concluir contra la línea base más fuerte, dejar
fuera la que fue mejor en la exploración dejaría la conclusión expuesta a la objeción más obvia.

---

## 23. Random Forest y red neuronal

**Hallazgo.** En la revisión del borrador, el director pidió ampliar la comparación a otros dos
algoritmos de Machine Learning.

**Decisión.** Se agregan Random Forest y un perceptrón multicapa (MLP), con el mismo protocolo
que XGBoost: mismas variables, mismas seis ventanas, predicción recursiva y las tres estrategias
(serie total, por serie y modelo único). XGBoost conserva exactamente su implementación, de modo
que sus resultados no cambian.

**Justificación.** Random Forest promedia árboles independientes, mientras XGBoost los encadena:
compararlos permite saber si la ventaja viene de los árboles o de la forma de combinarlos. Para la
red neuronal se eligió un MLP de dos capas ocultas y no una LSTM, coherente con la decisión de
descartar las redes profundas por el volumen de datos y con Helmini et al. (2024), que muestran que
las redes superficiales superan a las profundas en ese escenario. A diferencia de los árboles, la red
es sensible a la escala, por lo que cada serie se normaliza por su nivel medio antes de entrenarla.

---

## 24. Calidad de las gráficas

**Hallazgo.** El director observó que las gráficas del documento no tenían calidad suficiente. Se
dibujaban a 11 pulgadas de ancho con letra de 9 puntos, y al ajustarlas a la página el texto quedaba
en unos 5 puntos.

**Decisión.** Las gráficas se dibujan a un ancho cercano al de la página, con letra de 10 puntos, y
cada una se exporta también como imagen de 300 dpi en `salidas/figuras/`, de donde las toma el
documento. La gráfica de SHAP se rediseñó: importancia como porcentaje de la contribución total y
dirección del efecto en un panel propio, sin que los valores extremos aplasten la escala.

---

## 25. Evaluación de la red neuronal con diez semillas

**Hallazgo.** En la primera corrida con los seis modelos, la red neuronal por marca fue el mejor
modelo, con 6,20% de error. Ese resultado salió de una sola inicialización aleatoria. Al repetirla
con otras diez semillas, su error varió entre 6,56% y 10,51%, con promedio de 8,54%: solo cuatro de
diez quedaron por debajo de Prophet. Incluso promediando los pronósticos de diez redes, el resultado
dependió de cuáles diez se usaron: 6,97% con unas y 8,53% con otras. XGBoost, en cambio, varió entre
7,52% y 7,93% con cinco semillas.

**Decisión.** La red neuronal se evalúa con diez semillas, en todas las estrategias y
configuraciones. Su error en cada mes es el promedio de los errores de las diez redes, es decir, el
error esperado de una red entrenada con estos datos; se reporta además la dispersión entre semillas.
No se promedian los pronósticos, porque ese promedio también resultó inestable. La estabilidad de
XGBoost y Random Forest se documenta con un módulo aparte, que los repite con cinco semillas.

**Justificación.** Un modelo con componente aleatorio se evalúa por su desempeño esperado, no por una
corrida particular. Reportar la semilla favorable habría presentado como hallazgo lo que fue azar. La
inestabilidad misma es un resultado: coincide con la advertencia de Helmini et al. (2024) sobre las
redes neuronales con pocos datos por serie.
