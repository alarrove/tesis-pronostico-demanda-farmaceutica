"""
Modelo definitivo - comparacion de la linea base frente a Machine Learning
Trabajo Integrador | Universidad del Valle

Ejecuta la comparacion del OE4 y el OE5 en los dos niveles de desagregacion
evaluados durante el trabajo, con el mismo protocolo para ambos:

  NIVEL SKU (codigo de producto). Es como se planteo inicialmente. Obliga a
  arrancar en 2018, porque el proveedor recodifico sus productos sin
  reconstruir la historia y los codigos se fracturan en ese corte.

  NIVEL MARCA. Es el nivel adoptado. Se justifica por criterio de negocio,
  independiente del resultado: las estrategias comerciales, el presupuesto y la
  planeacion se definen por marca, no por SKU, y la marca es ademas el
  agrupador comun con el ERP que exige el OE3. El catalogo maestro une la
  historia anterior y posterior a la recodificacion, de modo que a este nivel
  hay 247 meses disponibles.

Ambos niveles se evaluan sobre UNIDADES y no sobre valor: la serie en pesos
incorpora la inflacion, y lo que el trabajo proyecta es demanda.

Protocolo: origen movil con seis ventanas de seis meses (36 meses de
evaluacion), reajuste de los modelos en cada origen y prediccion recursiva.
El error se mide sobre el total del segmento.

Salidas en salidas/:
    modelo_resumen.csv        MAPE por nivel, estrategia y modelo
    modelo_predicciones.csv   prediccion y valor real mes a mes, con horizonte

Uso:
    python modelo_definitivo.py
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from experimento_sensibilidad import (construir_panel, xgb_recursivo, entrenar_global,
                                      HORIZONTE, N_VENTANAS, MODELOS_ML,
                                      ml_recursivo, entrenar_global_ml,
                                      ESTRATEGIAS, pronosticar_estrategia)
from linea_base import LINEAS_BASE, descripcion, verificar_prophet, resumen_fallos
import anonimizacion as anon

DIR_SALIDAS = Path("salidas")

# HORIZONTE y N_VENTANAS se importan de experimento_sensibilidad.py, que es la
# unica fuente del protocolo de evaluacion.
METRICA = "DOSIS"       # unidades: la demanda, sin el efecto del precio

ESCENARIOS = {
    "SKU": {
        "nombre": "Nivel SKU (codigo de producto)",
        "unidad": "COD_FUENTE",
        "inicio": "2018-01-01",
    },
    "Marca": {
        "nombre": "Nivel de marca",
        "unidad": "MARCA",
        "inicio": None,
    },
}


def _registrar(filas, esc, ventana, estrategia, modelo, idx, real, pred, semilla=None):
    for h, (mes, r, p) in enumerate(zip(idx, real, pred), 1):
        filas.append({"escenario": esc, "ventana": ventana, "estrategia": estrategia,
                      "modelo": modelo, "semilla": semilla, "mes": mes, "horizonte": h,
                      "real": float(r), "pred": float(p)})


def correr_escenario(clave):
    cfg = ESCENARIOS[clave]
    t0 = time.time()
    panel, cobertura = construir_panel(cfg["unidad"], cfg["inicio"], METRICA)
    total = panel.sum(axis=1)
    print(f"\n### {cfg['nombre']}")
    print(f"    {panel.shape[1]} series | {panel.shape[0]} meses "
          f"({panel.index[0]:%Y-%m} a {panel.index[-1]:%Y-%m}) | "
          f"cobertura {cobertura*100:.1f}% de las unidades")

    origenes = [len(total) - HORIZONTE * (N_VENTANAS - k) for k in range(N_VENTANAS)]
    filas = []
    for v, ci in enumerate(origenes, 1):
        idx = total.index[ci:ci + HORIZONTE]
        real = total.iloc[ci:ci + HORIZONTE].values
        hist = total.iloc[:ci]
        print(f"    ventana {v}/{N_VENTANAS}: {idx[0]:%Y-%m} a {idx[-1]:%Y-%m}", flush=True)

        # Todos los modelos y estrategias por la misma funcion del protocolo.
        # La red neuronal entrega diez pronosticos, uno por semilla.
        for nombre, estrategias in ESTRATEGIAS.items():
            for est in estrategias:
                for semilla, pred in pronosticar_estrategia(nombre, est, panel, total, ci, idx):
                    _registrar(filas, clave, v, est, nombre, idx, real, pred, semilla)

    print(f"    tiempo: {(time.time()-t0)/60:.1f} min")
    d = pd.DataFrame(filas)
    d["series"] = panel.shape[1]
    d["meses_historia"] = panel.shape[0]
    return d


def resumir(pred: pd.DataFrame) -> pd.DataFrame:
    """
    Error por escenario, estrategia y modelo. Para la red neuronal, que tiene diez
    pronosticos por mes (uno por semilla), el error de cada mes es el promedio de
    los diez errores: el error esperado de una red entrenada con estos datos.
    """
    p = pred.copy()
    p["ape"] = (p["pred"] - p["real"]).abs() / p["real"].abs() * 100
    p["ae"] = (p["pred"] - p["real"]).abs()
    p["se"] = (p["pred"] - p["real"]) ** 2
    claves = ["escenario", "estrategia", "modelo"]
    punto = (p.groupby(claves + ["ventana", "mes", "horizonte"], as_index=False)
               .agg(ape=("ape", "mean"), ae=("ae", "mean"), se=("se", "mean"),
                    series=("series", "first"), meses_historia=("meses_historia", "first")))
    peor = (punto.groupby(claves + ["ventana"])["ape"].mean()
                 .groupby(claves).max().rename("MAPE_peor_ventana"))
    r = (punto.groupby(claves)
              .agg(MAPE=("ape", "mean"), MAE=("ae", "mean"), RMSE=("se", lambda x: np.sqrt(x.mean())),
                   series=("series", "first"), meses_historia=("meses_historia", "first"))
              .join(peor).reset_index())
    # Dispersion entre semillas del error medio (solo la red neuronal)
    con_sem = p.dropna(subset=["semilla"])
    if len(con_sem):
        desv = (con_sem.groupby(claves + ["semilla"])["ape"].mean()
                       .groupby(claves).std().rename("desv_semillas").reset_index())
        r = r.merge(desv, on=claves, how="left")
    else:
        r["desv_semillas"] = np.nan
    for c in ["MAPE", "MAE", "RMSE", "MAPE_peor_ventana", "desv_semillas"]:
        r[c] = r[c].round(2)
    r["posicion"] = r.groupby("escenario")["MAPE"].rank(method="min").astype(int)
    return r.sort_values(["escenario", "MAPE"])


def main():
    verificar_prophet()
    print(descripcion())
    print(f"Protocolo: {N_VENTANAS} ventanas de {HORIZONTE} meses | variable objetivo: unidades")

    pred = pd.concat([correr_escenario(k) for k in ESCENARIOS], ignore_index=True)
    res = resumir(pred)

    print("\n" + "=" * 82)
    print(f"MAPE SOBRE EL TOTAL DEL SEGMENTO ({HORIZONTE * N_VENTANAS} meses de evaluacion)")
    print("=" * 82)
    piv = res.pivot_table(index=["estrategia", "modelo"], columns="escenario", values="MAPE")
    print(piv[list(ESCENARIOS)].to_string())

    print("\nGanador por nivel:")
    for k in ESCENARIOS:
        g = res[res.escenario == k].iloc[0]
        print(f"  {ESCENARIOS[k]['nombre']:32s} -> {g.estrategia} / {g.modelo} ({g.MAPE}%)")

    DIR_SALIDAS.mkdir(exist_ok=True)
    # La version completa, con unidades, la usa generar_informe_modelo.py y queda
    # en salidas/privado, que el panel no expone. En salidas/ queda una copia
    # compartible: errores relativos, sin niveles ni errores en unidades.
    privado = DIR_SALIDAS / "privado"
    privado.mkdir(parents=True, exist_ok=True)
    pred.to_csv(privado / "modelo_predicciones.csv", index=False)
    res.to_csv(privado / "modelo_resumen.csv", index=False)

    if anon.ACTIVA:
        pub_res = res.drop(columns=["MAE", "RMSE"])
        pub_pred = pred.assign(error_pct=(pred["pred"] - pred["real"]) / pred["real"] * 100)
        pub_pred = pub_pred.drop(columns=["real", "pred"]).round({"error_pct": 2})
    else:
        pub_res, pub_pred = res, pred
    pub_res.to_csv(DIR_SALIDAS / "modelo_resumen.csv", index=False)
    pub_pred.to_csv(DIR_SALIDAS / "modelo_predicciones.csv", index=False)
    print(f"\nResultados exportados a {DIR_SALIDAS}/modelo_resumen.csv y modelo_predicciones.csv")
    print(f"Version completa, de uso interno, en {privado}")
    print(resumen_fallos())


if __name__ == "__main__":
    main()
