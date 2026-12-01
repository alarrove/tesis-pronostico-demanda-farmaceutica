"""
Ingenieria de variables y tratamiento de atipicos
Trabajo Integrador | Universidad del Valle

Cubre dos actividades del cronograma:

  Actividad 8 - Tratamiento de valores atipicos. Se implementan tres estrategias
  alternativas para poder elegirla con evidencia y no por criterio:
      'ninguno'      : la serie tal cual
      'supresion'    : winsorizacion de los residuos extremos (enfoque clasico
                       tipo Dixon/IQR sobre el residuo de la descomposicion)
      'intervencion' : la serie se conserva intacta y los episodios se
                       representan como variables explicativas

  Actividad 9 (parte) - Construccion de variables explicativas para el modelo
  de Machine Learning: rezagos, medias moviles, calendario y precio implicito.

Regla metodologica: todos los parametros que dependen de los datos (umbrales,
medias, limites de winsorizacion) se estiman UNICAMENTE sobre el conjunto de
entrenamiento y luego se aplican al de validacion. De lo contrario el backtest
deja de ser fuera de muestra.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

UMBRAL_Z = 3.0

# Episodios extraordinarios identificados en el analisis exploratorio.
# Se declaran por rango y no por mes suelto, para que el modelo aprenda el
# episodio como fenomeno y no como punto aislado.
EPISODIOS = {
    "covid_confinamiento": ("2020-03-01", "2020-08-01"),
    "rebote_omicron":      ("2021-12-01", "2022-08-01"),
}

# Temporadas respiratorias en Colombia (regimen bimodal de lluvias).
TEMPORADAS = {
    "temporada_1": [3, 4, 5, 12, 1],   # primera temporada de lluvias y fin de anio
    "temporada_2": [9, 10, 11, 6, 7],  # segunda temporada
}


# ---------------------------------------------------------------- atipicos

def detectar_atipicos(serie: pd.Series, period: int = 12, umbral: float = UMBRAL_Z):
    """Residuos de una descomposicion STL robusta que exceden el umbral en z."""
    stl = STL(serie, period=period, robust=True).fit()
    resid = stl.resid
    z = (resid - resid.mean()) / resid.std()
    return pd.DataFrame({"resid": resid, "z": z, "atipico": abs(z) > umbral})


def aplicar_tratamiento(train: pd.Series, test: pd.Series, estrategia: str,
                        umbral: float = UMBRAL_Z):
    """
    Devuelve (train_tratado, test_tratado, info).

    La deteccion y los limites se calculan solo sobre train. test nunca se
    modifica: es el dato real contra el que se evalua.
    """
    info = {"estrategia": estrategia, "meses_afectados": 0}

    if estrategia == "ninguno":
        return train.copy(), test.copy(), info

    if estrategia == "supresion":
        det = detectar_atipicos(train, umbral=umbral)
        tratado = train.copy()
        idx = det.index[det["atipico"]]
        # Se reemplaza el valor extremo por el limite de la banda de 3 sigmas
        # reconstruida sobre la serie sin el residuo excedente.
        ajuste = det.loc[idx, "z"].clip(-umbral, umbral) * det["resid"].std()
        tratado.loc[idx] = train.loc[idx] - det.loc[idx, "resid"] + ajuste
        info["meses_afectados"] = len(idx)
        info["meses"] = [f"{m:%Y-%m}" for m in idx]
        return tratado, test.copy(), info

    if estrategia == "intervencion":
        # La serie no se toca; el episodio se traslada a variables explicativas.
        info["variables"] = list(EPISODIOS)
        return train.copy(), test.copy(), info

    raise ValueError(f"Estrategia desconocida: {estrategia}")


# ---------------------------------------------------------------- variables

def _episodios(index: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    for nombre, (ini, fin) in EPISODIOS.items():
        out[nombre] = ((index >= pd.Timestamp(ini)) & (index <= pd.Timestamp(fin))).astype(int)
    return out


def construir_variables(total: pd.DataFrame, rezagos=(1, 2, 3, 12),
                        ventanas=(3, 6, 12)) -> pd.DataFrame:
    """
    Construye la matriz de variables sobre la serie agregada mensual.
    total debe traer columnas PESOS, DOSIS, PRECIO_IMPLICITO y venir indexada por mes.
    """
    df = total.copy()
    idx = df.index
    y = df["PESOS"]

    X = pd.DataFrame(index=idx)

    # Calendario
    X["mes_num"] = idx.month
    X["anio"] = idx.year
    X["t"] = np.arange(len(idx))                       # tendencia lineal
    X["sin_anual"] = np.sin(2 * np.pi * idx.month / 12)
    X["cos_anual"] = np.cos(2 * np.pi * idx.month / 12)
    X["sin_semestral"] = np.sin(4 * np.pi * idx.month / 12)
    X["cos_semestral"] = np.cos(4 * np.pi * idx.month / 12)

    # Temporadas respiratorias, que el termino anual simple no separa
    for nombre, meses in TEMPORADAS.items():
        X[nombre] = idx.month.isin(meses).astype(int)

    # Rezagos y medias moviles: siempre desplazados para no filtrar el presente
    for r in rezagos:
        X[f"lag_{r}"] = y.shift(r)
    for v in ventanas:
        X[f"ma_{v}"] = y.shift(1).rolling(v).mean()
        X[f"std_{v}"] = y.shift(1).rolling(v).std()
    X["var_anual"] = (y / y.shift(12) - 1).replace([np.inf, -np.inf], np.nan)

    # Senales de volumen y precio
    if "DOSIS" in df:
        X["dosis_lag_1"] = df["DOSIS"].shift(1)
    if "PRECIO_IMPLICITO" in df:
        X["precio_lag_1"] = df["PRECIO_IMPLICITO"].shift(1)
        X["precio_ma_12"] = df["PRECIO_IMPLICITO"].shift(1).rolling(12).mean()
    if "codigos_con_venta" in df:
        X["codigos_lag_1"] = df["codigos_con_venta"].shift(1)

    # Episodios extraordinarios
    X = X.join(_episodios(idx))

    return X


def particionar(X: pd.DataFrame, y: pd.Series, corte: pd.Timestamp):
    """Separa entrenamiento y validacion, descartando filas sin rezagos completos."""
    valido = X.dropna().index
    Xv, yv = X.loc[valido], y.loc[valido]
    tr = Xv.index < corte
    return Xv[tr], yv[tr], Xv[~tr], yv[~tr]
