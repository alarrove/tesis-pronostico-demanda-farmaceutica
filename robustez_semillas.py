"""
Robustez de los modelos de Machine Learning frente a la semilla aleatoria
Trabajo Integrador | Universidad del Valle

XGBoost y Random Forest tienen un componente aleatorio (submuestreo de registros
y variables). Este script repite su version por marca con cinco semillas, con el
mismo protocolo de seis ventanas, para medir cuanto cambia su error. La red
neuronal no se incluye aqui: su dispersion ya se mide en el modelo definitivo,
que la evalua con diez semillas.

Salida: salidas/robustez_semillas.csv (solo errores relativos).

Uso:
    python robustez_semillas.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd

import rutas  # noqa: F401  configura la salida en UTF-8 en Windows
import experimento_sensibilidad as es

SEMILLAS = range(5)


def estimador(nombre, semilla):
    if nombre == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.9,
                            colsample_bytree=0.9, random_state=semilla, n_jobs=2)
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(**es.RF_CONFIG, random_state=semilla, n_jobs=2)


def pronostico(nombre, semilla, hist, idx):
    X, y = es.matriz(hist)
    if len(X) < 24:
        return np.repeat(hist.iloc[-12:].mean(), len(idx))
    mod = estimador(nombre, semilla).fit(X, y)
    return es.ml_recursivo(nombre, hist, idx, mod, X.columns)


def main():
    panel, _ = es.construir_panel("MARCA", None, "DOSIS")
    total = panel.sum(axis=1)
    origenes = [len(total) - es.HORIZONTE * (es.N_VENTANAS - k) for k in range(es.N_VENTANAS)]
    filas = []
    for nombre in ["XGBoost", "Random Forest"]:
        for s in SEMILLAS:
            errores = []
            for ci in origenes:
                idx = total.index[ci:ci + es.HORIZONTE]
                real = total.iloc[ci:ci + es.HORIZONTE]
                pred = sum(pronostico(nombre, s, panel[c].iloc[:ci], idx) for c in panel.columns)
                errores.append(es.metricas(real, pred)["MAPE"])
            filas.append({"modelo": nombre, "estrategia": "Por marca", "semilla": s,
                          "MAPE": round(float(np.mean(errores)), 2),
                          "peor_ventana": round(float(max(errores)), 2)})
            print(f"{nombre:13s} semilla {s}: MAPE {np.mean(errores):.2f} | peor ventana {max(errores):.2f}",
                  flush=True)
    r = pd.DataFrame(filas)
    print("\nResumen por modelo:")
    print(r.groupby("modelo")["MAPE"].agg(["mean", "std", "min", "max"]).round(2).to_string())
    Path("salidas").mkdir(exist_ok=True)
    r.to_csv(Path("salidas") / "robustez_semillas.csv", index=False)
    print("\nResultados exportados a salidas/robustez_semillas.csv")


if __name__ == "__main__":
    main()
