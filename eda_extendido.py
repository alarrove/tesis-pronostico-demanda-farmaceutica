"""
Analisis exploratorio extendido
Trabajo Integrador | Universidad del Valle

Cuatro bloques que complementan el EDA base:

  A. Precio frente a volumen y descomposicion del crecimiento.
     La serie objetivo esta en pesos nominales, de modo que mezcla variacion de
     precio con variacion de demanda. Este bloque separa ambos efectos.

  B. Autocorrelacion y estacionariedad.
     Sustenta con evidencia los ordenes del modelo estadistico y la eleccion de
     rezagos para el modelo de Machine Learning, en lugar de fijarlos por
     convencion.

  C. Heterogeneidad del panel e intermitencia.
     Caracteriza las series individuales, que son las que efectivamente se
     modelan en el enfoque de panel: concentracion del valor, patrones de
     demanda y ciclo de vida de los productos.

  D. Estacionalidad por canal y agrupacion de series.
     Verifica si el patron estacional es homogeneo. Si no lo es, agregarlo
     cancela parte de la senal y conviene modelar por grupo.
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


# ====================================================== A. PRECIO Y VOLUMEN

def descomponer_crecimiento(datos: pd.DataFrame) -> pd.DataFrame:
    """
    Descompone la variacion anual del valor en efecto precio, efecto volumen y
    efecto mezcla, mediante un esquema de indices encadenados.

        valor = suma de (precio_i * cantidad_i)

        efecto volumen = suma(p0*q1) / suma(p0*q0) - 1
        efecto precio  = suma(p1*q1) / suma(p1*q0) - 1
        efecto mezcla  = residual que cierra la identidad

    Se calcula sobre los codigos presentes en ambos anios; los productos que
    entran o salen del portafolio se reportan aparte, porque su efecto no es ni
    precio ni volumen sino cambio de surtido.
    """
    d = datos.copy()
    d["anio"] = d["mes"].dt.year

    # Solo anios calendario completos: un anio parcial distorsiona la comparacion
    completos = d.groupby("anio")["mes"].nunique()
    completos = completos[completos == 12].index
    d = d[d["anio"].isin(completos)]
    g = (d.groupby(["anio", "COD_FUENTE"])
           .agg(pesos=("PESOS", "sum"), dosis=("DOSIS", "sum"))
           .reset_index())
    g = g[g["dosis"] > 0]
    g["precio"] = g["pesos"] / g["dosis"]

    filas = []
    anios = sorted(g["anio"].unique())
    for a0, a1 in zip(anios[:-1], anios[1:]):
        x0 = g[g.anio == a0].set_index("COD_FUENTE")
        x1 = g[g.anio == a1].set_index("COD_FUENTE")
        comunes = x0.index.intersection(x1.index)
        if len(comunes) < 5:
            continue

        p0, q0 = x0.loc[comunes, "precio"], x0.loc[comunes, "dosis"]
        p1, q1 = x1.loc[comunes, "precio"], x1.loc[comunes, "dosis"]

        v00, v01 = float((p0 * q0).sum()), float((p0 * q1).sum())
        v11, v10 = float((p1 * q1).sum()), float((p1 * q0).sum())

        vol = v01 / v00 - 1
        pre = v11 / v01 - 1
        total_comun = v11 / v00 - 1

        valor_a0 = float(x0["pesos"].sum())
        valor_a1 = float(x1["pesos"].sum())
        total_real = valor_a1 / valor_a0 - 1
        surtido = total_real - total_comun

        filas.append({
            "periodo": f"{a0}→{a1}",
            "crecimiento_total_%": round(total_real * 100, 1),
            "canasta_comparable_%": round(total_comun * 100, 1),
            "efecto_volumen_%": round(vol * 100, 1),
            "efecto_precio_%": round(pre * 100, 1),
            "efecto_surtido_%": round(surtido * 100, 1),
            "codigos_comunes": len(comunes),
            "peso_canasta_%": round(v00 / valor_a0 * 100, 1),
        })
    return pd.DataFrame(filas)


def comparar_pesos_dosis(total: pd.DataFrame) -> dict:
    """Contrasta la serie en valor con la serie en unidades."""
    t = total.copy()
    base_p = t["PESOS"].iloc[:12].mean()
    base_d = t["DOSIS"].iloc[:12].mean()
    t["idx_pesos"] = t["PESOS"] / base_p * 100
    t["idx_dosis"] = t["DOSIS"] / base_d * 100
    t["precio"] = (t["PESOS"] / t["DOSIS"]).where(t["DOSIS"] > 0)

    res = {}
    for col, nombre in [("PESOS", "pesos"), ("DOSIS", "dosis")]:
        stl = STL(t[col], period=12, robust=True).fit()
        v = np.array([stl.trend.var(), stl.seasonal.var(), stl.resid.var()])
        v = v / v.sum() * 100
        seas = stl.seasonal.groupby(stl.seasonal.index.month).mean()
        idx = seas / t[col].mean() * 100 + 100
        res[nombre] = {
            "tendencia": round(float(v[0]), 1),
            "estacionalidad": round(float(v[1]), 1),
            "residuo": round(float(v[2]), 1),
            "amplitud": round(float(idx.max() - idx.min()), 1),
            "pico": int(idx.idxmax()), "valle": int(idx.idxmin()),
            "crecimiento_total_%": round((t[col].iloc[-12:].sum() /
                                          t[col].iloc[:12].sum() - 1) * 100, 1),
        }
    res["serie"] = t
    res["precio_crecimiento_%"] = round(
        (t["precio"].iloc[-12:].mean() / t["precio"].iloc[:12].mean() - 1) * 100, 1)
    return res


# ================================================ B. AUTOCORRELACION

def analisis_temporal(serie: pd.Series, nlags: int = 24) -> dict:
    """ACF, PACF y pruebas de estacionariedad sobre la serie y sus diferencias."""
    transformaciones = {
        "Nivel": serie,
        "Primera diferencia": serie.diff().dropna(),
        "Diferencia estacional": serie.diff(12).dropna(),
        "Ambas diferencias": serie.diff().diff(12).dropna(),
    }

    pruebas = []
    for nombre, s in transformaciones.items():
        try:
            p_adf = adfuller(s, autolag="AIC")[1]
        except Exception:
            p_adf = np.nan
        try:
            p_kpss = kpss(s, regression="c", nlags="auto")[1]
        except Exception:
            p_kpss = np.nan

        # ADF: H0 = raiz unitaria. KPSS: H0 = estacionariedad.
        if p_adf < 0.05 and p_kpss > 0.05:
            veredicto = "Estacionaria"
        elif p_adf >= 0.05 and p_kpss <= 0.05:
            veredicto = "No estacionaria"
        else:
            veredicto = "Evidencia mixta"

        pruebas.append({"Transformación": nombre,
                        "p-valor ADF": round(float(p_adf), 4),
                        "p-valor KPSS": round(float(p_kpss), 4),
                        "Veredicto": veredicto})

    n = len(serie)
    banda = 1.96 / np.sqrt(n)
    a = acf(serie, nlags=nlags, fft=False)
    p = pacf(serie, nlags=min(nlags, n // 2 - 1))

    significativos_acf = [i for i in range(1, len(a)) if abs(a[i]) > banda]
    significativos_pacf = [i for i in range(1, len(p)) if abs(p[i]) > banda]

    return {"pruebas": pd.DataFrame(pruebas), "acf": a, "pacf": p, "banda": banda,
            "acf_significativos": significativos_acf,
            "pacf_significativos": significativos_pacf}


# ============================================ C. HETEROGENEIDAD DEL PANEL

def clasificar_demanda(serie: pd.Series) -> tuple:
    """
    Clasificacion de Syntetos-Boylan segun intervalo medio entre demandas (ADI)
    y coeficiente de variacion al cuadrado de las cantidades no nulas.

        ADI < 1.32 y CV2 < 0.49  -> suave
        ADI < 1.32 y CV2 >= 0.49 -> erratica
        ADI >= 1.32 y CV2 < 0.49 -> intermitente
        ADI >= 1.32 y CV2 >= 0.49 -> grumosa
    """
    no_cero = serie[serie != 0]
    if len(no_cero) < 2:
        return np.nan, np.nan, "Sin demanda suficiente"
    adi = len(serie) / len(no_cero)
    cv2 = (no_cero.std() / no_cero.mean()) ** 2 if no_cero.mean() else np.nan
    if adi < 1.32 and cv2 < 0.49:
        tipo = "Suave"
    elif adi < 1.32:
        tipo = "Errática"
    elif cv2 < 0.49:
        tipo = "Intermitente"
    else:
        tipo = "Grumosa"
    return round(float(adi), 2), round(float(cv2), 2), tipo


def perfilar_panel(datos: pd.DataFrame) -> dict:
    panel = (datos.groupby(["COD_FUENTE", "mes"])["PESOS"].sum()
                  .unstack("COD_FUENTE").fillna(0.0).sort_index())

    filas = []
    for col in panel.columns:
        s = panel[col]
        adi, cv2, tipo = clasificar_demanda(s)
        no_cero = s[s != 0]
        filas.append({
            "COD_FUENTE": col,
            "valor": float(s.sum()),
            "meses_con_venta": int((s != 0).sum()),
            "cobertura_%": round((s != 0).mean() * 100, 1),
            "ADI": adi, "CV2": cv2, "patron": tipo,
            "primer_mes": no_cero.index.min() if len(no_cero) else pd.NaT,
            "ultimo_mes": no_cero.index.max() if len(no_cero) else pd.NaT,
        })
    perfil = pd.DataFrame(filas).sort_values("valor", ascending=False)
    perfil["valor_%"] = (perfil["valor"] / perfil["valor"].sum() * 100).round(3)
    perfil["acumulado_%"] = perfil["valor_%"].cumsum().round(1)

    # Concentracion
    v = np.sort(perfil["valor"].values)
    cum = np.cumsum(v) / v.sum()
    gini = float(1 - 2 * np.trapezoid(cum, dx=1 / len(v)) + 1 / len(v))

    n80 = int((perfil["acumulado_%"] <= 80).sum()) + 1
    n = len(perfil)

    # Ciclo de vida dentro de la ventana
    ini, fin = panel.index.min(), panel.index.max()
    nacen = int((perfil["primer_mes"] > ini + pd.DateOffset(months=6)).sum())
    mueren = int((perfil["ultimo_mes"] < fin - pd.DateOffset(months=6)).sum())

    return {"panel": panel, "perfil": perfil, "gini": round(gini, 3),
            "n_total": n, "n80": n80, "pct80": round(n80 / n * 100, 1),
            "nacen": nacen, "mueren": mueren,
            "patrones": perfil["patron"].value_counts().to_dict(),
            "patrones_valor": (perfil.groupby("patron")["valor_%"].sum()
                               .round(1).sort_values(ascending=False).to_dict())}


# ================================ D. ESTACIONALIDAD POR CANAL Y AGRUPACION

def estacionalidad_por_canal(datos: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for canal, g in datos.groupby("SUBCANAL_TQ"):
        s = g.groupby("mes")["PESOS"].sum().sort_index()
        if len(s) < 36 or s.sum() == 0:
            continue
        stl = STL(s, period=12, robust=True).fit()
        seas = stl.seasonal.groupby(stl.seasonal.index.month).mean()
        out[canal] = (seas / s.mean() * 100 + 100).round(1)
    return pd.DataFrame(out).rename(index=lambda m: MESES[m - 1].capitalize())


def agrupar_series(panel: pd.DataFrame, perfil: pd.DataFrame,
                   k: int = 3, top: int = 40) -> dict:
    """
    Agrupa las series de mayor valor por su perfil estacional normalizado.
    Si los grupos difieren, la pertenencia al grupo es una variable util para
    el modelo de panel.
    """
    from sklearn.cluster import KMeans

    cols = perfil.head(top)["COD_FUENTE"].tolist()
    perfiles = {}
    for c in cols:
        s = panel[c]
        if (s != 0).sum() < 36:
            continue
        m = s.groupby(s.index.month).mean()
        if m.mean() == 0:
            continue
        perfiles[c] = (m / m.mean()).values

    if len(perfiles) < k:
        return {}

    X = np.vstack(list(perfiles.values()))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)

    res = pd.DataFrame(X, index=list(perfiles.keys()),
                       columns=[MESES[i].capitalize() for i in range(12)])
    res["grupo"] = km.labels_ + 1
    centros = res.groupby("grupo").mean().round(2)
    tam = res["grupo"].value_counts().sort_index()
    valor = (perfil.set_index("COD_FUENTE").loc[res.index]
             .groupby(res["grupo"])["valor_%"].sum().round(1))

    resumen = []
    for g in centros.index:
        fila = centros.loc[g]
        resumen.append({"Grupo": int(g), "Series": int(tam[g]),
                        "% del valor": float(valor[g]),
                        "Mes pico": fila.idxmax(), "Mes valle": fila.idxmin(),
                        "Amplitud": round(float(fila.max() - fila.min()), 2)})
    return {"centros": centros, "resumen": pd.DataFrame(resumen), "asignacion": res}
