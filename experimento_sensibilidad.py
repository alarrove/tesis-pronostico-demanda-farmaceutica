"""
Analisis de sensibilidad del diseno experimental
Trabajo Integrador | Universidad del Valle

Responde la pregunta que un evaluador hara sobre cada decision de diseno:
"y si hubieran hecho otra cosa, la conclusion seria la misma?"

El diseno parte de la configuracion definitiva del trabajo y cambia UN solo
factor a la vez, de modo que cada fila responde una pregunta concreta:

  Definitiva          Marca, historia completa, unidades
  Si fuera por SKU    Cambia el nivel        (el SKU obliga a iniciar en 2018)
  Si se cortara 2018  Cambia la ventana
  Si fuera en pesos   Cambia la variable objetivo
  Planteamiento original: SKU, 2018 y pesos, como se formulo al inicio

Todas usan el mismo protocolo que modelo_definitivo.py: origen movil, seis
ventanas de seis meses, prediccion recursiva y error sobre el total del
segmento. El protocolo se define aqui y modelo_definitivo.py lo importa, para
que ambos scripts no puedan desalinearse.

La configuracion definitiva se eligio por criterio de negocio, no por estos
resultados. Este analisis no la justifica: muestra que tan sensible es la
conclusion a cada decision.

Salidas en salidas/:
    experimento_sensibilidad.csv          MAPE por configuracion, estrategia y modelo
    experimento_sensibilidad_ventanas.csv MAPE por ventana, para medir consistencia

Uso:
    python experimento_sensibilidad.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from pipeline_nielsen import preparar
from variables_y_atipicos import EPISODIOS, TEMPORADAS
from linea_base import LINEAS_BASE, descripcion, verificar_prophet, resumen_fallos

DIR_SALIDAS = Path("salidas")
SALIDA = DIR_SALIDAS / "experimento_sensibilidad.csv"

# Protocolo de evaluacion. Es la unica fuente: modelo_definitivo.py lo importa.
HORIZONTE = 6           # meses, segun la propuesta
N_VENTANAS = 6          # 6 x 6 = 36 meses de evaluacion
MIN_MESES = 48
COBERTURA_VALOR = 0.90
REZAGOS = (1, 2, 3, 6, 12)
VENTANAS_MA = (3, 6, 12)

# Configuracion del modelo global de panel. Es la unica fuente: la usan
# modelo_definitivo.py (evaluacion) y generar_informe_modelo.py (curva de
# validacion y SHAP), de modo que el informe explica el mismo modelo que evalua.
# La profundidad se fijo por parsimonia con la curva de validacion a nivel de
# marca, sobre una ventana anterior al periodo de evaluacion: desde 3 en adelante
# el error de validacion es practicamente igual, y se elige el modelo mas simple.
XGB_GLOBAL = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
}

# Configuraciones a contrastar. La primera es la definitiva; las demas cambian un
# solo factor respecto de ella. 'pregunta' es la que responde cada fila.
CONFIGURACIONES = [
    {"clave": "definitiva", "etiqueta": "Configuracion definitiva",
     "pregunta": "Configuracion elegida por criterio de negocio",
     "factor": "-", "unidad": "MARCA", "inicio": None, "metrica": "DOSIS"},
    {"clave": "sku", "etiqueta": "Si fuera por SKU",
     "pregunta": "Que pasaria si se modelara por SKU en lugar de por marca?",
     "factor": "Nivel", "unidad": "COD_FUENTE", "inicio": "2018-01-01", "metrica": "DOSIS"},
    {"clave": "corte2018", "etiqueta": "Si se cortara en 2018",
     "pregunta": "Que pasaria si se usara solo la historia desde 2018?",
     "factor": "Ventana", "unidad": "MARCA", "inicio": "2018-01-01", "metrica": "DOSIS"},
    {"clave": "pesos", "etiqueta": "Si fuera en pesos",
     "pregunta": "Que pasaria si se modelara el valor en lugar de las unidades?",
     "factor": "Variable", "unidad": "MARCA", "inicio": None, "metrica": "PESOS"},
    {"clave": "original", "etiqueta": "Planteamiento original",
     "pregunta": "Que habria concluido el trabajo con el planteamiento inicial?",
     "factor": "Todos", "unidad": "COD_FUENTE", "inicio": "2018-01-01", "metrica": "PESOS"},
]


def metricas(y_real, y_pred):
    y_real = np.asarray(y_real, float); y_pred = np.asarray(y_pred, float)
    err = y_real - y_pred
    ok = y_real != 0
    return {"MAPE": float(np.mean(np.abs(err[ok] / y_real[ok])) * 100),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAE": float(np.mean(np.abs(err)))}


# ---------------------------------------------------------------- panel

def construir_panel(unidad, inicio, metrica):
    s = preparar({"mes_inicio": inicio})
    d = s.datos
    if unidad == "MARCA":
        d = d[d["MARCA"] != "(sin homologar)"]

    panel = (d.groupby([unidad, "mes"])[metrica].sum()
              .unstack(unidad).sort_index().fillna(0.0))
    panel = panel.loc[:, (panel != 0).sum() >= MIN_MESES]

    ranking = panel.sum().sort_values(ascending=False)
    acum = ranking.cumsum() / ranking.sum()
    sel = acum[acum <= COBERTURA_VALOR].index.tolist() or ranking.index[:20].tolist()
    panel = panel[sel]
    return panel, ranking[sel].sum() / ranking.sum()


def fila(hist, mes, serie_id=None):
    f = {"mes_num": mes.month,
         "sin_anual": np.sin(2 * np.pi * mes.month / 12),
         "cos_anual": np.cos(2 * np.pi * mes.month / 12),
         "sin_semestral": np.sin(4 * np.pi * mes.month / 12),
         "cos_semestral": np.cos(4 * np.pi * mes.month / 12)}
    for n, ms in TEMPORADAS.items():
        f[n] = int(mes.month in ms)
    for n, (a, b) in EPISODIOS.items():
        f[n] = int(pd.Timestamp(a) <= mes <= pd.Timestamp(b))
    for r in REZAGOS:
        f[f"lag_{r}"] = hist.iloc[-r] if len(hist) >= r else np.nan
    for v in VENTANAS_MA:
        f[f"ma_{v}"] = hist.iloc[-v:].mean() if len(hist) >= v else np.nan
    f["nivel_medio"] = hist.iloc[-12:].mean() if len(hist) >= 12 else np.nan
    if serie_id is not None:
        f["serie"] = serie_id
    return f


def matriz(serie, serie_id=None):
    filas, y, idx = [], [], []
    minimo = max(max(REZAGOS), max(VENTANAS_MA))
    for i, mes in enumerate(serie.index):
        if i < minimo:
            continue
        filas.append(fila(serie.iloc[:i], mes, serie_id))
        y.append(serie.iloc[i]); idx.append(mes)
    return pd.DataFrame(filas, index=idx), pd.Series(y, index=idx)


def xgb_recursivo(hist, mes_idx, modelo=None, cols=None, serie_id=None):
    from xgboost import XGBRegressor
    if modelo is None:
        X, y = matriz(hist, serie_id)
        if len(X) < 24:
            return np.repeat(hist.iloc[-12:].mean(), len(mes_idx))
        modelo = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3,
                              subsample=0.9, colsample_bytree=0.9,
                              random_state=42, n_jobs=2).fit(X, y)
        cols = X.columns
    h = hist.copy(); out = []
    for mes in mes_idx:
        f = pd.DataFrame([fila(h, mes, serie_id)])[cols]
        p = float(modelo.predict(f)[0])
        out.append(p)
        h = pd.concat([h, pd.Series([p], index=[mes])])
    return np.array(out)


def entrenar_global(panel, hasta):
    from xgboost import XGBRegressor
    Xs, ys = [], []
    for i, col in enumerate(panel.columns):
        X, y = matriz(panel[col].loc[:hasta], serie_id=i)
        Xs.append(X); ys.append(y)
    X = pd.concat(Xs); y = pd.concat(ys)
    mod = XGBRegressor(**XGB_GLOBAL, random_state=42, n_jobs=2).fit(X, y)
    return mod, X.columns


# ---------------------------------------------------------------- corrida

# ---------------------------------------------------------------- modelos de ML
# Tres modelos de Machine Learning con el mismo protocolo: mismas variables,
# mismas ventanas y prediccion recursiva. XGBoost conserva exactamente su
# implementacion anterior (xgb_recursivo, entrenar_global), de modo que sus
# resultados no cambian al agregar los otros dos.
#
#   Random Forest  Promedia arboles independientes (bagging). Comparado con
#                  XGBoost, que encadena arboles (boosting), permite ver si la
#                  ventaja viene de los arboles o de la forma de combinarlos.
#   Red neuronal   Perceptron multicapa con dos capas ocultas. Es una red
#                  superficial: con pocas series, Helmini et al. (2024) muestran
#                  que superan a las redes profundas como la LSTM.
MODELOS_ML = ["XGBoost", "Random Forest", "Red neuronal"]

# La red neuronal es muy sensible a la inicializacion aleatoria de sus pesos: con
# una sola semilla, su error a nivel de marca vario entre 6,6% y 10,5%. Por eso se
# evalua con diez semillas y se reporta su error ESPERADO (el promedio del error
# de las diez redes) y la dispersion entre ellas. No se promedian los pronosticos:
# ese promedio tambien resulto inestable con diez redes. XGBoost y Random Forest
# varian mucho menos (ver robustez_semillas.py) y se evaluan con una semilla.
SEMILLAS_RED = list(range(10))

RF_CONFIG = {"n_estimators": 300, "min_samples_leaf": 2, "max_features": 0.6}
MLP_CONFIG = {"hidden_layer_sizes": (32, 16), "activation": "relu", "alpha": 1e-3,
              "learning_rate_init": 1e-3, "max_iter": 1000, "early_stopping": True,
              "validation_fraction": 0.15, "n_iter_no_change": 30}


def _crear(nombre, semilla=None):
    if nombre == "Random Forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**RF_CONFIG, random_state=42, n_jobs=2)
    if nombre == "Red neuronal":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), MLPRegressor(**MLP_CONFIG,
                                                           random_state=42 if semilla is None else semilla))
    raise ValueError(f"Modelo desconocido: {nombre}")


def _escala(serie):
    """Nivel medio de la serie, para normalizarla antes de la red neuronal."""
    pos = serie[serie > 0]
    return float(pos.mean()) if len(pos) else 1.0


def ml_recursivo(nombre, hist, mes_idx, modelo=None, cols=None, serie_id=None, semilla=None):
    """
    Pronostico recursivo de cualquiera de los tres modelos de ML. La red
    neuronal trabaja sobre la serie dividida por su nivel medio, porque a
    diferencia de los arboles es sensible a la escala; el pronostico se
    devuelve en la escala original.
    """
    if nombre == "XGBoost":
        return xgb_recursivo(hist, mes_idx, modelo, cols, serie_id)
    normalizar = nombre == "Red neuronal"
    esc = _escala(hist) if normalizar else 1.0
    sid = None if normalizar else serie_id       # la red no usa el identificador
    h = hist.astype(float) / esc
    if modelo is None:
        X, y = matriz(h, sid)
        if len(X) < 24:
            return np.repeat(hist.iloc[-12:].mean(), len(mes_idx))
        modelo = _crear(nombre, semilla).fit(X, y)
        cols = X.columns
    out = []
    for mes in mes_idx:
        f = pd.DataFrame([fila(h, mes, sid)])[cols]
        p = float(modelo.predict(f)[0])
        out.append(p)
        h = pd.concat([h, pd.Series([p], index=[mes])])
    return np.array(out) * esc


def entrenar_global_ml(nombre, panel, hasta, semilla=None):
    """Modelo unico sobre todas las series del panel, para cualquiera de los tres."""
    if nombre == "XGBoost":
        return entrenar_global(panel, hasta)
    normalizar = nombre == "Red neuronal"
    Xs, ys = [], []
    for i, col in enumerate(panel.columns):
        s_ = panel[col].loc[:hasta].astype(float)
        if normalizar:
            s_ = s_ / _escala(s_)
        X, y = matriz(s_, None if normalizar else i)
        Xs.append(X); ys.append(y)
    X = pd.concat(Xs); y = pd.concat(ys)
    return _crear(nombre, semilla).fit(X, y), X.columns


# Estrategias que se evaluan para cada modelo
ESTRATEGIAS = {**{m: ["Agregado", "Bottom-up"] for m in ["SARIMA", "Prophet", "Holt-Winters"]},
               **{m: ["Agregado", "Bottom-up", "Panel global"] for m in MODELOS_ML}}


def pronosticar_estrategia(nombre, estrategia, panel, total, ci, idx):
    """
    Pronosticos del total del segmento para un modelo y una estrategia, como lista
    de (semilla, pronostico): diez elementos para la red neuronal, uno para el resto.
    """
    salida = []
    for semilla in (SEMILLAS_RED if nombre == "Red neuronal" else [None]):
        if nombre in LINEAS_BASE:
            fn = LINEAS_BASE[nombre]
            if estrategia == "Agregado":
                pred = fn(total.iloc[:ci], idx)
            else:
                pred = sum(fn(panel[c].iloc[:ci], idx) for c in panel.columns)
        elif estrategia == "Agregado":
            pred = ml_recursivo(nombre, total.iloc[:ci], idx, semilla=semilla)
        elif estrategia == "Bottom-up":
            pred = sum(ml_recursivo(nombre, panel[c].iloc[:ci], idx, semilla=semilla)
                       for c in panel.columns)
        else:
            mod, cols = entrenar_global_ml(nombre, panel, panel.index[ci - 1], semilla=semilla)
            pred = sum(ml_recursivo(nombre, panel[c].iloc[:ci], idx, mod, cols, serie_id=i, semilla=semilla)
                       for i, c in enumerate(panel.columns))
        salida.append((semilla, np.asarray(pred, dtype=float)))
    return salida


def correr(cfg):
    panel, cobertura = construir_panel(cfg["unidad"], cfg["inicio"], cfg["metrica"])
    total = panel.sum(axis=1)
    print(f"\n### {cfg['etiqueta']}")
    print(f"    {panel.shape[1]} series | {panel.shape[0]} meses "
          f"({panel.index[0]:%Y-%m} a {panel.index[-1]:%Y-%m}) | "
          f"cobertura {cobertura*100:.1f}%")

    origenes = [len(total) - HORIZONTE * (N_VENTANAS - k) for k in range(N_VENTANAS)]
    filas = []
    for v, ci in enumerate(origenes, 1):
        idx = total.index[ci:ci + HORIZONTE]
        real = total.iloc[ci:ci + HORIZONTE]
        hist_tot = total.iloc[:ci]

        for nombre, estrategias in ESTRATEGIAS.items():
            for est in estrategias:
                for semilla, pred in pronosticar_estrategia(nombre, est, panel, total, ci, idx):
                    filas.append({"Ventana": v, "Estrategia": est, "Modelo": nombre,
                                  "Semilla": semilla, **metricas(real, pred)})

    det = pd.DataFrame(filas)
    # Error esperado por ventana: promedio sobre las semillas (solo cambia la red)
    por_v = det.groupby(["Estrategia", "Modelo", "Ventana"], as_index=False)["MAPE"].mean()
    r = (por_v.groupby(["Estrategia", "Modelo"])
              .agg(MAPE=("MAPE", "mean"), peor_ventana=("MAPE", "max"),
                   desv_ventanas=("MAPE", "std"))
              .round(2).reset_index())
    # Dispersion entre semillas del error medio, para la red neuronal
    sem = (det.dropna(subset=["Semilla"]).groupby(["Estrategia", "Modelo", "Semilla"])["MAPE"].mean()
              .groupby(["Estrategia", "Modelo"]).std().round(2).rename("desv_semillas").reset_index())
    r = r.merge(sem, on=["Estrategia", "Modelo"], how="left")
    meta = {"clave": cfg["clave"], "Configuracion": cfg["etiqueta"],
            "pregunta": cfg["pregunta"], "factor": cfg["factor"],
            "nivel": "Marca" if cfg["unidad"] == "MARCA" else "SKU",
            "ventana": "Completa" if cfg["inicio"] is None else "Desde 2018",
            "variable": "Unidades" if cfg["metrica"] == "DOSIS" else "Pesos",
            "series": panel.shape[1], "meses": panel.shape[0],
            "desde": f"{panel.index[0]:%Y-%m}"}
    for k, v_ in meta.items():
        r[k] = v_; det[k] = v_
    print(r[["Estrategia", "Modelo", "MAPE", "peor_ventana"]]
          .sort_values("MAPE").to_string(index=False))
    return r, det


def main():
    verificar_prophet()
    print(descripcion())
    print(f"Protocolo: {N_VENTANAS} ventanas de {HORIZONTE} meses")
    resultados = [correr(c) for c in CONFIGURACIONES]
    todo = pd.concat([r for r, _ in resultados], ignore_index=True)
    ventanas = pd.concat([d for _, d in resultados], ignore_index=True)

    print("\n" + "=" * 92)
    print("MAPE POR CONFIGURACION (error sobre el total del segmento)")
    print("=" * 92)
    piv = todo.pivot_table(index=["Estrategia", "Modelo"],
                           columns="Configuracion", values="MAPE")
    print(piv[[c["etiqueta"] for c in CONFIGURACIONES]].to_string())

    print("\nGanador por configuracion:")
    for c in CONFIGURACIONES:
        s = todo[todo.clave == c["clave"]].sort_values("MAPE").iloc[0]
        print(f"  {c['etiqueta']:26s} -> {s.Estrategia} / {s.Modelo} ({s.MAPE}%)")

    DIR_SALIDAS.mkdir(exist_ok=True)
    todo.to_csv(SALIDA, index=False)
    # El MAE y el RMSE estan en unidades y revelan el volumen: se omiten si se anonimiza
    import anonimizacion as anon
    if anon.ACTIVA:
        ventanas = ventanas.drop(columns=[c for c in ("MAE", "RMSE") if c in ventanas.columns])
    ventanas.to_csv(DIR_SALIDAS / "experimento_sensibilidad_ventanas.csv", index=False)
    print(f"\nResultados exportados a {SALIDA} y experimento_sensibilidad_ventanas.csv")
    print(resumen_fallos())

    # El informe HTML se genera al final de la misma corrida, para que el
    # resultado quede listo para revisar sin un segundo paso. Si fallara, los
    # CSV ya estan guardados y el informe puede regenerarse por separado con
    # generar_informe_sensibilidad.py, sin repetir los ocho minutos de calculo.
    try:
        import generar_informe_sensibilidad
        print("\nGenerando el informe HTML...")
        generar_informe_sensibilidad.main()
    except Exception as e:
        print(f"\nAviso: no se pudo generar el informe HTML ({type(e).__name__}: {e}).")
        print("Los resultados estan guardados. Ejecuta: python generar_informe_sensibilidad.py")
    return todo


if __name__ == "__main__":
    main()
