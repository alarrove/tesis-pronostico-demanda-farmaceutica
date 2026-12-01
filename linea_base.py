"""
Lineas base estadisticas (OE4)
Trabajo Integrador | Universidad del Valle

Expone las tres lineas base del trabajo, siempre las tres y siempre por nombre:

  SARIMA        SARIMA(1,1,1)(1,1,1)12. Prevista en la propuesta aprobada y la
                mejor de la fase exploratoria. El orden es coherente con el
                analisis de la serie: una diferencia regular y una estacional.
  Prophet       Modelo aditivo de tendencia y estacionalidad (Taylor y Letham,
                2018). Tambien prevista en la propuesta.
  Holt-Winters  Suavizado exponencial triple, recomendado por Ribeiro et al.
                (2022) para ventas farmaceuticas con estacionalidad marcada.

La conclusion del OE5 se establece contra la MAS FUERTE de las tres en cada
configuracion. Compararse con la mas debil inflaria la ventaja del Machine
Learning.

Decision de diseno: este modulo NO sustituye un modelo por otro. Una version
anterior cambiaba a Holt-Winters en silencio cuando Prophet no estaba
disponible, lo que hacia que la linea base dependiera del equipo en que se
ejecutaba. Ahora, si Prophet no esta disponible, la ejecucion se detiene con
instrucciones para instalarlo.
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MINIMO_OBSERVACIONES = 24      # dos ciclos anuales para estimar estacionalidad


# ---------------------------------------------------------------- verificacion

def verificar_prophet():
    """Comprueba que Prophet y su motor de calculo funcionen; si no, se detiene."""
    import logging
    mensajes = []

    class _Captura(logging.Handler):
        def emit(self, r):
            mensajes.append(r.getMessage())

    # Prophet esconde la causa real en su registro interno: se captura para mostrarla
    lg = logging.getLogger("prophet")
    nivel, h = lg.level, _Captura()
    lg.setLevel(logging.DEBUG); lg.addHandler(h)
    try:
        from prophet import Prophet
        # Instanciar no basta: Prophet falla al cargar su motor, no al importarse
        Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False)
    except Exception as e:
        causa = " | ".join(m for m in mensajes if "backend" in m.lower() or "cmdstan" in m.lower())
        raise RuntimeError(
            (f"Causa reportada por Prophet: {causa}\n" if causa else "") +
            "Prophet no esta disponible en este entorno "
            f"({type(e).__name__}: {e}).\n"
            "Es una de las tres lineas base del trabajo y no se reemplaza por otra.\n"
            "Solucion: ejecuta instalar.bat, que crea un entorno con Python 3.13 o 3.12 "
            "e instala Prophet.\nSi ya lo hiciste, verifica que el panel se abra con "
            "iniciar_panel.bat y no con otra instalacion de Python.\n"
            "Para mas detalle ejecuta: .venv\\Scripts\\python.exe diagnostico_prophet.py"
        ) from None
    finally:
        lg.removeHandler(h); lg.setLevel(nivel)


# Series en que SARIMA no convergio y se uso el mismo mes del anio anterior.
# Se reportan al final de cada corrida: no es una sustitucion silenciosa.
FALLOS = {"SARIMA": 0}
INTENTOS = {"SARIMA": 0}


def descripcion():
    return "Lineas base: SARIMA, Prophet y Holt-Winters; se concluye contra la mas fuerte"


def resumen_fallos():
    i, f = INTENTOS["SARIMA"], FALLOS["SARIMA"]
    if not i:
        return "SARIMA: sin ajustes en esta corrida"
    return (f"SARIMA: {f} de {i} ajustes ({f / i * 100:.1f}%) no convergieron y usaron "
            "el mismo mes del anio anterior")


# ---------------------------------------------------------------- modelos

def _sin_historia(hist, indice):
    return (hist != 0).sum() < MINIMO_OBSERVACIONES


def pronostico_prophet(hist: pd.Series, indice: pd.DatetimeIndex) -> np.ndarray:
    if _sin_historia(hist, indice):
        return np.repeat(hist.iloc[-12:].mean(), len(indice))
    from prophet import Prophet
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, seasonality_mode="multiplicative")
    m.fit(pd.DataFrame({"ds": hist.index, "y": hist.values}))
    return m.predict(pd.DataFrame({"ds": indice}))["yhat"].values


def pronostico_sarima(hist: pd.Series, indice: pd.DatetimeIndex) -> np.ndarray:
    """
    SARIMA(1,1,1)(1,1,1)12, la misma especificacion de la fase exploratoria. Si el
    ajuste falla en una serie individual, se usa el mismo mes del anio anterior
    (pronostico estacional ingenuo) y el caso se cuenta en FALLOS.
    """
    if _sin_historia(hist, indice):
        return np.repeat(hist.iloc[-12:].mean(), len(indice))
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    INTENTOS["SARIMA"] += 1
    n = len(indice)
    try:
        m = SARIMAX(hist.astype(float), order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        pred = np.asarray(m.forecast(steps=n), dtype=float)
        if not np.isfinite(pred).all():
            raise ValueError("pronostico no finito")
        return pred
    except Exception:
        FALLOS["SARIMA"] += 1
        ultimo_anio = hist.iloc[-12:].values
        return np.array([ultimo_anio[i % 12] for i in range(n)], dtype=float)


def pronostico_holt_winters(hist: pd.Series, indice: pd.DatetimeIndex) -> np.ndarray:
    """
    Suavizado exponencial triple. Multiplicativo cuando la serie es estrictamente
    positiva, como recomienda la literatura para estacionalidad proporcional al
    nivel; aditivo en caso contrario o si el multiplicativo no converge.
    """
    if _sin_historia(hist, indice):
        return np.repeat(hist.iloc[-12:].mean(), len(indice))
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    s = hist.astype(float)
    n = len(indice)
    estacional = "mul" if (s > 0).all() else "add"
    try:
        mod = ExponentialSmoothing(s, trend="add", seasonal=estacional, seasonal_periods=12,
                                   initialization_method="estimated").fit()
        pred = np.asarray(mod.forecast(n), dtype=float)
        if not np.isfinite(pred).all():
            raise ValueError("pronostico no finito")
        return pred
    except Exception:
        mod = ExponentialSmoothing(s, trend="add", seasonal="add", seasonal_periods=12,
                                   initialization_method="estimated").fit()
        return np.asarray(mod.forecast(n), dtype=float)


# Las dos lineas base, por nombre. El orden define el orden en las tablas.
LINEAS_BASE = {
    "SARIMA": pronostico_sarima,
    "Prophet": pronostico_prophet,
    "Holt-Winters": pronostico_holt_winters,
}


def es_linea_base(modelo) -> bool:
    return modelo in LINEAS_BASE


def familia(modelo) -> str:
    return "Línea base" if es_linea_base(modelo) else "Machine Learning"


if __name__ == "__main__":
    verificar_prophet()
    print(descripcion())
    idx = pd.date_range("2018-01-01", periods=80, freq="MS")
    serie = pd.Series(np.linspace(100, 160, 80) + 12 * np.sin(2 * np.pi * idx.month / 12),
                      index=idx)
    fut = pd.date_range(idx[-1] + pd.DateOffset(months=1), periods=6, freq="MS")
    for nombre, fn in LINEAS_BASE.items():
        print(f"{nombre:13s}", np.round(fn(serie, fut), 1))
