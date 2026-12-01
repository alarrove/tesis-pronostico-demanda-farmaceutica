# Proyecto Integrador — Código

Modelo predictivo de demanda de los segmentos respiratorio y bucofaríngeo, a partir del
panel Nielsen (sell-out) y la colocación del ERP (sell-in).

Alejandro Arroyave Velásquez · Universidad del Valle · Maestría en Analítica e
Inteligencia de Negocios · Director: Orlando Joaqui Barandica

---

## Puesta en marcha

Necesitas tres cosas: **Windows con Python 3.13 o 3.12**, este código y los **cuatro archivos de datos**.

**1. Descomprime el proyecto en una carpeta local**, por ejemplo `C:\Proyecto\`. Evita
OneDrive: la sincronización bloquea archivos mientras los scripts escriben.

**2. Instala, una sola vez.** Doble clic en `instalar.bat`. Crea un entorno virtual propio en
`.venv` e instala las librerías. Tarda unos minutos.

**3. Coloca los datos en la carpeta `entradas`.** O cárgalos desde el panel con el botón
**Cargar**, que los guarda con el nombre correcto aunque en tu equipo se llamen distinto.

| Archivo | Contenido |
|---|---|
| `NIELSEN_ANTIGRIPALES.parquet` | Panel Nielsen, mercado antigripal |
| `NIELSEN_BUCO.parquet` | Panel Nielsen, mercado bucofaríngeo |
| `Maestra.xlsx` | Catálogo maestro de ambas fuentes |
| `DELTAIN_IQVIA_Clientes_Especiales.xlsx` | Colocación al distribuidor (ERP) |

**4. Abre el panel.** Doble clic en `iniciar_panel.bat`. Se abre el navegador en
`http://127.0.0.1:8770`. Con los cuatro insumos en verde, usa **Ejecutar todo en orden**.

Opcional: un archivo `logo_univalle.png` en la carpeta del proyecto, para que el panel muestre
el escudo.

### Estructura de carpetas

```
Proyecto/
  instalar.bat            instalación, una sola vez
  iniciar_panel.bat       abre el panel
  entradas/               datos de entrada (no se versionan)
    anteriores/           respaldo automático al reemplazar un insumo
  salidas/                todo lo que genera el proyecto (no se versiona)
    privado/              mapa de anonimización: NO compartir
    logs/                 registro de cada ejecución
    figuras/              gráficas en 300 dpi para el documento
  *.py                    código
  obsoleto/               versiones reemplazadas
```

### El panel

Arriba, los cuatro insumos con su ubicación, tamaño y fecha, y un botón para cargar o
reemplazar cada uno. Al reemplazar, la versión anterior se respalda en `entradas/anteriores`.
El panel verifica que el archivo sea del formato correcto antes de aceptarlo. Los botones
**Abrir carpeta de entradas** y **Abrir carpeta de salidas** abren el explorador.

Abajo, los módulos en orden, cada uno con su estado, su duración, su registro y los enlaces a
lo que generó. **Ejecutar todo en orden** corre la cadena completa y se detiene en el primer
módulo que falle. Mientras algo se ejecuta, no se pueden cargar insumos ni lanzar otro módulo.

Después de reemplazar `panel_control.py`, ciérralo con `Ctrl+C` y vuelve a abrirlo.

---

## Forma manual: por consola

| # | Comando | Qué hace | Salida |
|---|---|---|---|
| 1 | `py pipeline_nielsen.py` | Verifica el sell-out | Consola |
| 2 | `py pipeline_deltain.py` | Verifica el sell-in | Consola |
| 3 | `py analisis_gap.py` | Brecha colocación–evacuación (OE3) | `analisis_gap.xlsx` |
| 4 | `py ejecutar_eda_extendido.py` | Análisis exploratorio | `eda_extendido.xlsx` |
| 5 | `py generar_informe_ciclo.py` | Informe del ciclo de datos | `informe_ciclo_completo.html` |
| 6 | `py modelo_definitivo.py` | Comparación SKU frente a marca (OE4, OE5) | `modelo_resumen.csv`, `modelo_predicciones.csv` |
| 7 | `py generar_informe_modelo.py` | Informe de resultados | `informe_modelo.html` |

Todas las salidas quedan en `salidas/`. El paso 7 requiere haber corrido el 6.

**Verificación de los pasos 1 y 2.** El primero debe reportar 633 códigos, 98 marcas y 77,6%
de cobertura de la maestra. El segundo, 95% de universo comparable y 100% de cobertura. Si no
coincide, revisar los insumos antes de continuar.

**Opcional, para la sustentación.** Responde la pregunta "¿y si hubieran hecho otra cosa?":

```
py experimento_sensibilidad.py
```

Parte de la configuración definitiva y cambia un solo factor a la vez: nivel, ventana y variable
objetivo, más el planteamiento original. Usa exactamente el mismo protocolo que
`modelo_definitivo.py`, que lo importa de ahí. Al terminar deja `informe_sensibilidad.html`,
pensado para proyectar. Tarda unos ocho minutos. Si solo quieres reconstruir el HTML sin repetir
el cálculo, `py generar_informe_sensibilidad.py` lo hace en segundos.

---

## Confidencialidad

Todo lo que queda en `salidas/` se genera anonimizado y se puede compartir: informes, Excel,
CSV y registros. Las marcas aparecen como Marca A, B, C; la compañía como una farmacéutica
colombiana; los niveles absolutos como índice base 100; no hay códigos internos, errores en
unidades ni participaciones de mercado propias.

Lo sensible vive solo en `salidas/privado/`, que el panel no expone:

| Archivo | Contenido |
|---|---|
| `mapa_anonimizacion.csv` | Correspondencia entre alias y nombre real |
| `modelo_resumen.csv` y `modelo_predicciones.csv` | Resultados completos, en unidades, que usa el informe del modelo |

**Esa carpeta no debe adjuntarse ni compartirse.** El `.gitignore` la excluye.

Para generar versiones internas con nombres y cifras reales, poner `ACTIVA = False` en
`anonimizacion.py`.

## Configuración definitiva

| Ámbito | Decisión | Razón |
|---|---|---|
| Nivel de análisis | Marca | Las estrategias se definen por marca; único nivel que cruza con el ERP |
| Variable objetivo | Unidades | El valor incorpora la inflación |
| Ventana | Historia completa, 247 meses | La maestra une la codificación anterior y posterior a 2018 |
| Evaluación | Seis ventanas de seis meses | Con tres el resultado dependía del periodo |
| Líneas base | SARIMA, Prophet y Holt-Winters, siempre las tres | Se concluye contra la más fuerte; compararse con la más débil inflaría la ventaja del ML |
| Modelo de ML | XGBoost con predicción recursiva | — |

El detalle y la evidencia de cada decisión están en `bitacora_decisiones.md`.

---

## Archivos

### Módulos base

| Archivo | Función |
|---|---|
| `pipeline_nielsen.py` | Unifica los archivos Nielsen y cruza la maestra |
| `pipeline_deltain.py` | Prepara la colocación y homologa el canal |
| `linea_base.py` | Las tres líneas base: SARIMA, Prophet y Holt-Winters; se detiene si falta Prophet |
| `eda_extendido.py` | Bloques del análisis exploratorio |
| `variables_y_atipicos.py` | Episodios, temporadas y variables explicativas |
| `anonimizacion.py` | Reglas de confidencialidad que aplican todos los informes |
| `rutas.py` | Ubicación de entradas y salidas; lista de insumos |

### Scripts

| Archivo | Función |
|---|---|
| `analisis_gap.py` | OE3 |
| `ejecutar_eda_extendido.py` | Análisis exploratorio |
| `generar_informe_ciclo.py` | Informe del ciclo de datos |
| `modelo_definitivo.py` | OE4 y OE5 |
| `generar_informe_modelo.py` | Informe de resultados |
| `robustez_semillas.py` | Estabilidad de XGBoost y Random Forest frente a la semilla (opcional) |
| `experimento_sensibilidad.py` | Análisis de sensibilidad; define el protocolo y la configuración de XGBoost |
| `generar_informe_sensibilidad.py` | Informe de sensibilidad para la sustentación |
| `panel_control.py` | Panel de ejecución |

### `obsoleto/`

Versiones reemplazadas. Se conservan como evidencia de las decisiones metodológicas.

| Archivo | Motivo |
|---|---|
| `comparacion_modelos.py` | Evaluaba con información que en operación no existe. **Resultados no válidos** |
| `generar_informe_eda.py` | Reemplazado por `generar_informe_ciclo.py` |
| `backtesting_movil.py` | Comparación a nivel agregado sobre valor; reemplazada por `modelo_definitivo.py` |
| `experimento_panel.py` | Comparación por código sobre valor; reemplazada por `modelo_definitivo.py` |
| `verificacion_consistencia_serie.py` | Su función quedó absorbida por los pipelines |
| `homologacion_canales.py` y `canales_config.xlsx` | La homologación de canal la hace `pipeline_deltain.py` |

---

## Documentación

| Archivo | Contenido |
|---|---|
| `bitacora_decisiones.md` | Las 17 decisiones, con hallazgo, evidencia y justificación |
| `evaluacion_graficos_eda.md` | Qué gráficas se usan y por qué |
| `LEEME.md` | Este archivo |
