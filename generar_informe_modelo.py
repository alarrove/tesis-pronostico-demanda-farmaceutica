"""
Generador del informe del modelo
Trabajo Integrador | Universidad del Valle

Produce salidas/informe_modelo.html: el documento de resultados del OE3, OE4 y
OE5. Explica por que el trabajo se resuelve a nivel de marca y deja documentado
lo que ocurre a nivel de SKU, e integra las graficas pertinentes al problema
segun la evaluacion registrada en evaluacion_graficos_eda.md.

Requiere haber ejecutado antes modelo_definitivo.py, que deja en salidas/ los
archivos modelo_resumen.csv y modelo_predicciones.csv. El resto de los calculos
(curva de validacion, SHAP, dependencia parcial, diagnostico de residuos,
agrupamiento y brecha) se hace en esta ejecucion.

Uso:
    python generar_informe_modelo.py
"""

import base64
import io
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import anonimizacion as anon
from linea_base import es_linea_base, descripcion

# Diferencia de MAPE por debajo de la cual dos modelos se consideran empatados.
# XGBoost varia algunas decimas entre equipos y versiones de las librerias, de
# modo que una diferencia menor no puede atribuirse a ninguno de los dos.
UMBRAL_EMPATE = 0.25

DIR_SALIDAS = Path("salidas")
SALIDA = DIR_SALIDAS / "informe_modelo.html"
CORTE_VALIDACION = 18            # meses reservados para la curva de validacion

AZUL, GRIS, ROJO = "#2563eb", "#94a3b8", "#dc2626"
VERDE, NARANJA, MORADO = "#059669", "#ea580c", "#7c3aed"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "none", "axes.facecolor": "none",
                     "savefig.facecolor": "none"})

NOMBRES_VARIABLE = {
    "lag_1": "Rezago 1 mes", "lag_2": "Rezago 2 meses", "lag_3": "Rezago 3 meses",
    "lag_6": "Rezago 6 meses", "lag_12": "Rezago 12 meses",
    "ma_3": "Media móvil 3 meses", "ma_6": "Media móvil 6 meses", "ma_12": "Media móvil 12 meses",
    "nivel_medio": "Nivel medio del último año", "mes_num": "Mes del año",
    "sin_anual": "Ciclo anual (seno)", "cos_anual": "Ciclo anual (coseno)",
    "sin_semestral": "Ciclo semestral (seno)", "cos_semestral": "Ciclo semestral (coseno)",
    "temporada_1": "Primera temporada respiratoria", "temporada_2": "Segunda temporada respiratoria",
    "covid_confinamiento": "Episodio confinamiento 2020", "rebote_omicron": "Episodio rebote 2022",
    "serie": "Identificador de marca",
}


# ---------------------------------------------------------------- utilidades

MESES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
            "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def mes_es(ts):
    ts = pd.Timestamp(ts)
    return f"{MESES_ES[ts.month - 1]} de {ts.year}"


def num(x, dec=0):
    return f"{float(x):,.{dec}f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def png(fig, nombre=None):
    """Imagen para el HTML y, si tiene nombre, copia a 300 dpi para el documento."""
    if nombre:
        destino = Path("salidas") / "figuras"
        destino.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino / f"modelo_{nombre}.png", dpi=300, bbox_inches="tight", facecolor="white")
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=130, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def figura(b64, pie):
    return (f'<figure><img src="data:image/png;base64,{b64}" alt="{pie}">'
            f'<figcaption>{pie}</figcaption></figure>')


def OBS(t): return f'<div class="nota obs"><span class="et">Observación</span><p>{t}</p></div>'
def DEC(t): return f'<div class="nota dec"><span class="et">Decisión</span><p>{t}</p></div>'
def ALE(t): return f'<div class="nota ale"><span class="et">Advertencia</span><p>{t}</p></div>'


def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / np.abs(y).sum() * 100)


# ---------------------------------------------------------------- calculos

def cargar_resultados():
    # Se usa la version completa de salidas/privado; si no existe, por ser de una
    # corrida anterior a la anonimizacion, se toma la de salidas/.
    privado = DIR_SALIDAS / "privado"
    base = privado if (privado / "modelo_predicciones.csv").exists() else DIR_SALIDAS
    r = base / "modelo_resumen.csv"
    p = base / "modelo_predicciones.csv"
    if not r.exists() or not p.exists():
        raise FileNotFoundError(
            "No se encontraron los resultados del modelo. "
            "Ejecuta primero: python modelo_definitivo.py")
    res = pd.read_csv(r)
    pred = pd.read_csv(p, parse_dates=["mes"])
    return res, pred


def panel_marca():
    from experimento_sensibilidad import construir_panel
    from modelo_definitivo import METRICA
    panel, cob = construir_panel("MARCA", None, METRICA)
    return panel, cob


def curva_validacion(panel):
    """
    Error de entrenamiento y de validacion de XGBoost segun la profundidad.

    La ventana de validacion termina justo antes de la primera ventana del
    backtesting, de modo que la eleccion del hiperparametro no usa ningun dato
    del periodo con el que despues se evalua el modelo.
    """
    from xgboost import XGBRegressor
    from experimento_sensibilidad import matriz, XGB_GLOBAL
    from modelo_definitivo import HORIZONTE, N_VENTANAS
    n_eval = HORIZONTE * N_VENTANAS
    fin_val = panel.index[len(panel) - n_eval]
    ini_val = panel.index[len(panel) - n_eval - CORTE_VALIDACION]
    Xs, ys = [], []
    for i, col in enumerate(panel.columns):
        X, y = matriz(panel[col], serie_id=i)
        Xs.append(X); ys.append(y)
    X = pd.concat(Xs); y = pd.concat(ys)
    tr = X.index < ini_val
    va = (X.index >= ini_val) & (X.index < fin_val)
    filas = []
    for d in [1, 2, 3, 4, 5, 6, 8, 10]:
        # Misma configuracion del modelo global; solo varia la profundidad
        m = XGBRegressor(**{**XGB_GLOBAL, "max_depth": d},
                         random_state=42, n_jobs=2).fit(X[tr], y[tr])
        filas.append({"profundidad": d,
                      "entrenamiento": wape(y[tr], m.predict(X[tr])),
                      "validacion": wape(y[va], m.predict(X[va]))})
    r = pd.DataFrame(filas)
    r.attrs["ventana"] = (ini_val, panel.index[len(panel) - n_eval - 1])
    return r


def modelo_interpretable(panel):
    """Modelo global de referencia para SHAP y dependencia parcial."""
    from xgboost import XGBRegressor
    from experimento_sensibilidad import matriz, XGB_GLOBAL
    corte = panel.index[-CORTE_VALIDACION]
    Xs, ys = [], []
    for i, col in enumerate(panel.columns):
        X, y = matriz(panel[col].loc[:corte], serie_id=i)
        Xs.append(X); ys.append(y)
    X = pd.concat(Xs).reset_index(drop=True); y = pd.concat(ys).reset_index(drop=True)
    m = XGBRegressor(**XGB_GLOBAL, random_state=42, n_jobs=2).fit(X, y)
    return m, X


def valores_shap(modelo, X):
    """SHAP nativo de XGBoost: no requiere la libreria shap."""
    import xgboost as xgb
    contrib = modelo.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns)


def dependencia_parcial(modelo, X, variable, puntos=20):
    grid = np.unique(np.quantile(X[variable], np.linspace(0.02, 0.98, puntos)))
    salida = []
    for v in grid:
        Xm = X.copy(); Xm[variable] = v
        salida.append(float(modelo.predict(Xm).mean()))
    return grid, np.array(salida)


def residuos_linea_base(panel, modelo="Prophet"):
    """Residuos dentro de la muestra de la linea base indicada, sobre la serie total."""
    s = panel.sum(axis=1).astype(float)
    s = s.iloc[:-CORTE_VALIDACION]
    if modelo == "SARIMA":
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        m = SARIMAX(s, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        return (s - m.fittedvalues).iloc[25:]       # descarta el arranque de las diferencias
    if modelo == "Prophet":
        from prophet import Prophet
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                    daily_seasonality=False, seasonality_mode="multiplicative")
        m.fit(pd.DataFrame({"ds": s.index, "y": s.values}))
        ajuste = m.predict(pd.DataFrame({"ds": s.index}))["yhat"].values
        return (s - ajuste).iloc[12:]
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    est = "mul" if (s > 0).all() else "add"
    m = ExponentialSmoothing(s, trend="add", seasonal=est, seasonal_periods=12,
                             initialization_method="estimated").fit()
    return (s - m.fittedvalues).iloc[12:]


def agrupamiento(panel, kmax=8):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    perfiles = {}
    for c in panel.columns:
        s = panel[c]
        m = s.groupby(s.index.month).mean()
        if m.mean() > 0:
            perfiles[c] = (m / m.mean()).values
    X = np.vstack(list(perfiles.values()))
    filas = []
    for k in range(2, min(kmax, len(X) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
        filas.append({"k": k, "inercia": km.inertia_,
                      "silueta": silhouette_score(X, km.labels_)})
    return pd.DataFrame(filas), len(X)


def pruebas_ks(panel):
    """
    Compara la dinamica mensual entre periodos. Ademas de la prueba de
    Kolmogorov-Smirnov, separa si la diferencia esta en la media (el crecimiento)
    o en la dispersion (la volatilidad), y aisla el efecto de la pandemia.
    """
    from scipy.stats import ks_2samp, levene
    s = panel.sum(axis=1).astype(float)
    dl = np.log(s.replace(0, np.nan)).diff().dropna()
    out = {}
    for nombre, corte in [("2018", "2018-01-01"), ("2020", "2020-01-01")]:
        a = dl[dl.index < corte]; b = dl[dl.index >= corte]
        st, p = ks_2samp(a, b)
        out[nombre] = {"a": a, "b": b, "D": float(st), "p": float(p),
                       "desv_a": float(a.std()), "desv_b": float(b.std())}
    # Sin pandemia: el regimen reciente frente al previo a la recodificacion
    pre = dl[dl.index < "2018-01-01"]
    pre_pand = dl[(dl.index >= "2018-01-01") & (dl.index < "2020-01-01")]
    post = dl[dl.index >= "2023-01-01"]
    out["sin_pandemia"] = {
        "p_pre_post": float(ks_2samp(pre, post)[1]),
        "p_lev_pre_post": float(levene(pre, post).pvalue),
        "p_1819_post": float(ks_2samp(pre_pand, post)[1]),
        "desv_pre": float(pre.std()), "desv_post": float(post.std()),
        "media_pre": float(pre.mean()), "media_post": float(post.mean()),
    }
    return out


def brecha():
    try:
        import analisis_gap as ag
        so, si, ctx = ag.construir()
        resumen, anual, series = ag.resumir(so, si, ctx["marcas_comunes"])
        return resumen, anual, series, ctx
    except Exception as e:
        print(f"  Aviso: no se pudo calcular la brecha ({type(e).__name__}: {e})")
        return None, None, None, None


# ---------------------------------------------------------------- graficos

def graficos(res, pred, val, shap, X, modelo, resid, clus, ks, gap_series):
    G = {}

    # 1. Comparacion SKU frente a marca
    piv = res.pivot_table(index=["estrategia", "modelo"], columns="escenario", values="MAPE")
    etiquetas = [f"{e}\n{m}" for e, m in piv.index]
    x = np.arange(len(piv)); w = .38
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    for i, (esc, col) in enumerate([("SKU", GRIS), ("Marca", AZUL)]):
        if esc in piv.columns:
            b = ax.bar(x + (i - .5) * w, piv[esc], w, color=col, label=f"Nivel {esc}")
            for r, v in zip(b, piv[esc]):
                ax.text(r.get_x() + r.get_width() / 2, v + .1, num(v, 1),
                        ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(etiquetas, fontsize=8)
    ax.set_ylabel("MAPE (%)"); ax.legend(frameon=False, fontsize=8.5); ax.grid(alpha=.15, axis="y")
    G["niveles"] = png(fig, "niveles")

    # 2. Pronostico frente a real, nivel marca
    pm = pred[pred.escenario == "Marca"]
    # Para graficar, las diez redes de un mismo mes se resumen en su promedio;
    # los errores siguen calculandose fila por fila (error esperado).
    def _uno(g):
        return (g.groupby(["ventana", "mes", "horizonte"], as_index=False)[["pred", "real"]].mean()
                 .sort_values("mes"))
    rm = res[res.escenario == "Marca"]
    mejor = rm.iloc[0]
    # Contraste: el mejor modelo de la otra familia. Si gana XGBoost, se compara
    # con la mejor linea base; si gana la linea base, con el mejor XGBoost.
    if es_linea_base(mejor.modelo):
        mejor_ml = rm[~rm.modelo.map(es_linea_base)].iloc[0]
    else:
        mejor_ml = rm[rm.modelo.map(es_linea_base)].iloc[0]
    q = (pm[(pm.estrategia == mejor.estrategia) & (pm.modelo == mejor.modelo)]
         .assign(ape=lambda d: (d.pred - d.real).abs() / d.real)
         .groupby("horizonte")["ape"].quantile(.8))
    real = pm.groupby("mes")["real"].first()
    hist_ini = real.index.min() - pd.DateOffset(months=24)

    from experimento_sensibilidad import construir_panel
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    pan_tot = PANEL_MARCA.sum(axis=1)
    pan_tot = pan_tot[pan_tot.index >= hist_ini]
    # Factor de escala: 1 con nombres reales; indice base 100 si se anonimiza.
    # Real, pronosticos y bandas usan el mismo factor, asi que la lectura no cambia.
    f = 100 / pan_tot.iloc[:12].mean() if anon.ACTIVA else 1.0
    ax.plot(pan_tot.index, pan_tot.values * f, color="#475569", lw=1.3, label="Real")
    sel = _uno(pm[(pm.estrategia == mejor.estrategia) & (pm.modelo == mejor.modelo)])
    for v, g in sel.groupby("ventana"):
        g = g.sort_values("mes")
        banda = g["pred"].values * q.reindex(g["horizonte"]).values
        ax.fill_between(g["mes"], (g["pred"] - banda) * f, (g["pred"] + banda) * f, color=AZUL, alpha=.12,
                        label="Intervalo empírico del 80%" if v == 1 else None)
        ax.plot(g["mes"], g["pred"] * f, color=AZUL, lw=1.4,
                label=f"{mejor.modelo.replace('Linea', 'Línea')} ({mejor.estrategia.lower()})" if v == 1 else None)
    sml = _uno(pm[(pm.estrategia == mejor_ml.estrategia) & (pm.modelo == mejor_ml.modelo)])
    for v, g in sml.groupby("ventana"):
        g = g.sort_values("mes")
        ax.plot(g["mes"], g["pred"] * f, color=NARANJA, lw=1.1, ls="--",
                label=f"{mejor_ml.modelo.replace('Linea', 'Línea')} ({mejor_ml.estrategia.lower()})" if v == 1 else None)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_ylabel(anon.etiqueta_nivel("Unidades")); ax.grid(alpha=.15)
    G["pronostico"] = png(fig, "pronostico")

    # 2b. Error por ventana de evaluacion
    pv = (pm.assign(ape=lambda d: (d.pred - d.real).abs() / d.real * 100,
                    et=lambda d: d.modelo + " · " + d.estrategia.str.lower())
            .groupby(["ventana", "et"])["ape"].mean().unstack())
    ini = pm.groupby("ventana")["mes"].min()
    fig, ax = plt.subplots(figsize=(8.5, 3.1))
    cols_v = {c: (AZUL if c.startswith("Linea") else NARANJA) for c in pv.columns}
    estilos = {c: ("-" if "agregado" in c else "--" if "bottom" in c else ":") for c in pv.columns}
    for c in pv.columns:
        ax.plot(range(1, len(pv) + 1), pv[c], marker="o", ms=4, lw=1.5,
                color=cols_v[c], ls=estilos[c], label=c)
    ax.set_xticks(range(1, len(pv) + 1))
    ax.set_xticklabels([f"{MESES_ES[ini[v].month-1][:3]} {ini[v].year}" for v in pv.index], fontsize=8)
    ax.set_xlabel("Inicio de la ventana de seis meses"); ax.set_ylabel("MAPE (%)")
    ax.legend(frameon=False, fontsize=7.5, ncol=3); ax.grid(alpha=.15)
    G["ventanas"] = png(fig, "ventanas")

    # 3. Error por horizonte
    pm2 = pm.assign(ape=lambda d: (d.pred - d.real).abs() / d.real * 100)
    fig, ax = plt.subplots(figsize=(8, 2.9))
    colores = {"Agregado|SARIMA": "#0f766e", "Bottom-up|SARIMA": "#5eead4",
               "Agregado|Prophet": AZUL, "Bottom-up|Prophet": "#60a5fa",
               "Agregado|Holt-Winters": "#1e3a8a", "Bottom-up|Holt-Winters": "#93c5fd",
               "Agregado|XGBoost": "#fdba74", "Bottom-up|XGBoost": NARANJA,
               "Panel global|XGBoost": MORADO,
               "Agregado|Random Forest": "#86efac", "Bottom-up|Random Forest": VERDE,
               "Panel global|Random Forest": "#166534",
               "Agregado|Red neuronal": "#f9a8d4", "Bottom-up|Red neuronal": "#db2777",
               "Panel global|Red neuronal": "#831843"}
    for (e, m), g in pm2.groupby(["estrategia", "modelo"]):
        h = g.groupby("horizonte")["ape"].mean()
        ax.plot(h.index, h.values, marker="o", ms=3.5, lw=1.4,
                color=colores.get(f"{e}|{m}", GRIS), label=f"{m} · {e.lower()}")
    ax.set_xlabel("Meses hacia adelante"); ax.set_ylabel("MAPE (%)")
    ax.set_xticks(range(1, 7)); ax.legend(frameon=False, fontsize=7.5, ncol=2); ax.grid(alpha=.15)
    G["horizonte"] = png(fig, "horizonte")

    # 4. Residuos a lo largo del tiempo
    fig, ax = plt.subplots(figsize=(8.5, 2.7))
    for g, col, et in [(sel, AZUL, f"{mejor.modelo.replace('Linea', 'Línea')} · {mejor.estrategia.lower()}"),
                       (sml, NARANJA, f"{mejor_ml.modelo.replace('Linea', 'Línea')} · {mejor_ml.estrategia.lower()}")]:
        e = g.groupby("mes").apply(lambda d: ((d.pred - d.real) / d.real * 100).mean())
        ax.bar(e.index, e.values, width=20, color=col, alpha=.6, label=et)
    ax.axhline(0, color="#475569", lw=.8)
    ax.set_ylabel("Error (%)\n+ sobreestima"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.15)
    G["residuos"] = png(fig, "residuos")

    # 5. Curva de validacion
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    ax.plot(val.profundidad, val.entrenamiento, marker="o", color=AZUL, label="Entrenamiento")
    ax.plot(val.profundidad, val.validacion, marker="o", color=ROJO, label="Validación")
    ax.fill_between(val.profundidad, val.entrenamiento, val.validacion, color=ROJO, alpha=.06)
    ax.set_xlabel("Profundidad de los árboles (complejidad)"); ax.set_ylabel("WAPE (%)")
    ax.legend(frameon=False, fontsize=8.5); ax.grid(alpha=.15)
    G["validacion"] = png(fig, "validacion")

    # 6. SHAP: importancia y dispersion
    # Los valores SHAP estan en unidades del objetivo. Anonimizados se expresan
    # como porcentaje del nivel medio de la serie, que conserva la comparacion
    # entre variables sin revelar el volumen.
    nivel = X["lag_1"].mean() if "lag_1" in X else 1.0
    fs = 100 / nivel if anon.ACTIVA and nivel else 1.0
    et_efecto = "% del nivel medio" if anon.ACTIVA else "unidades"
    shap = shap * fs
    imp = shap.abs().mean().sort_values(ascending=True).tail(10)
    part = imp / shap.abs().mean().sum() * 100        # % de la contribucion total
    etq = [NOMBRES_VARIABLE.get(c, c) for c in imp.index]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 7.6), height_ratios=[1, 1.25])
    barras = a1.barh(etq, part.values, color=AZUL)
    for b_, v in zip(barras, part.values):
        a1.text(b_.get_width() + .6, b_.get_y() + b_.get_height() / 2, f"{v:.1f}%".replace(".", ","),
                va="center", fontsize=9)
    a1.set_xlabel("Participación en la contribución total del modelo (%)")
    a1.set_title("Importancia de cada variable", loc="left", fontweight="bold")
    a1.set_xlim(0, part.max() * 1.15); a1.grid(alpha=.15, axis="x")
    rng = np.random.default_rng(0)
    for i, c in enumerate(imp.index):
        v = shap[c].values
        col = X[c].rank(pct=True).values
        sc = a2.scatter(v, i + rng.uniform(-.28, .28, len(v)), c=col, cmap="coolwarm", s=7, alpha=.7)
    lo, hi = np.nanpercentile(shap[imp.index].values, [1, 99])
    a2.set_xlim(lo - (hi - lo) * .05, hi + (hi - lo) * .05)
    a2.set_yticks(range(len(imp))); a2.set_yticklabels(etq)
    a2.axvline(0, color="#475569", lw=.8)
    a2.set_xlabel(f"Efecto sobre la predicción ({et_efecto})")
    a2.set_title("Dirección del efecto", loc="left", fontweight="bold"); a2.grid(alpha=.15, axis="x")
    cb = fig.colorbar(sc, ax=a2, fraction=.03, pad=.02, ticks=[.05, .95])
    cb.ax.set_yticklabels(["bajo", "alto"]); cb.set_label("Valor de la variable", fontsize=9)
    fig.tight_layout()
    G["shap"] = png(fig, "shap")

    # 7. Dependencia parcial de las dos variables mas importantes
    top = [c for c in shap.abs().mean().sort_values(ascending=False).index if c != "serie"][:2]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.8))
    for ax, c in zip(axes, top):
        gx, gy = dependencia_parcial(modelo, X, c)
        # Las variables de nivel (rezagos, medias moviles) y la prediccion se
        # escalan igual que SHAP; las de calendario se dejan como estan.
        de_nivel = c.startswith(("lag_", "ma_", "nivel"))
        ax.plot(gx * (fs if de_nivel else 1), gy * fs, color=AZUL, lw=1.6)
        ax.set_xlabel(NOMBRES_VARIABLE.get(c, c) + (f" ({et_efecto})" if de_nivel else ""))
        ax.set_ylabel(f"Predicción media ({et_efecto})")
        ax.grid(alpha=.15)
    G["pdp"] = png(fig, "pdp"); G["_pdp_vars"] = top

    # 8. QQ de residuos
    from scipy import stats
    # La normalidad no depende de la escala: el residuo se expresa como
    # porcentaje del nivel medio de la serie si se anonimiza.
    r_ = resid.values * (100 / PANEL_MARCA.sum(axis=1).mean() if anon.ACTIVA else 1.0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3))
    (osm, osr), (pend, inter, _) = stats.probplot(r_, dist="norm")
    a1.scatter(osm, osr, s=10, color=AZUL)
    a1.plot(osm, pend * np.array(osm) + inter, color=ROJO, ls="--", lw=1)
    a1.set_xlabel("Cuantiles teóricos"); a1.set_ylabel("Cuantiles de los residuos" + (" (%)" if anon.ACTIVA else ""))
    a1.set_title("Gráfico QQ", loc="left", fontsize=9); a1.grid(alpha=.15)
    a2.hist(r_, bins=30, color=AZUL, alpha=.7)
    a2.set_title("Distribución de los residuos", loc="left", fontsize=9); a2.grid(alpha=.15)
    G["qq"] = png(fig, "qq")

    # 9. Kolmogorov-Smirnov
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.8))
    for ax, (k, d) in zip(axes, [(k, v) for k, v in ks.items() if k in ("2018", "2020")]):
        for serie, col, et in [(d["a"], GRIS, f"antes de {k}"), (d["b"], AZUL, f"desde {k}")]:
            xs = np.sort(serie.values); ax.step(xs, np.arange(1, len(xs) + 1) / len(xs),
                                                color=col, label=et, where="post")
        ax.set_title(f"Corte {k} · D = {d['D']:.3f} · p = {d['p']:.3f}", loc="left", fontsize=9)
        ax.set_xlabel("Variación mensual (log)"); ax.set_ylabel("Probabilidad acumulada")
        ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.15)
    G["ks"] = png(fig, "ks")

    # 10. Codo y silueta
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 2.8))
    kbest = int(clus.loc[clus.silueta.idxmax(), "k"])
    a1.plot(clus.k, clus.inercia, marker="o", color=AZUL)
    a1.axvline(kbest, color=ROJO, ls="--", lw=1)
    a1.set_xlabel("Número de grupos"); a1.set_ylabel("Inercia")
    a1.set_title("Curva de codo", loc="left", fontsize=9); a1.grid(alpha=.15)
    a2.plot(clus.k, clus.silueta, marker="o", color=VERDE)
    a2.axvline(kbest, color=ROJO, ls="--", lw=1)
    a2.set_xlabel("Número de grupos"); a2.set_ylabel("Coeficiente de silueta")
    a2.set_title("Curva de silueta", loc="left", fontsize=9); a2.grid(alpha=.15)
    G["clusters"] = png(fig, "clusters"); G["_kbest"] = kbest

    # 11. Brecha colocacion frente a evacuacion
    if gap_series:
        from analisis_gap import PESO_MINIMO_COLOCACION
        principales = [m for m, j in gap_series.items()
                       if j.attrs.get("peso_colocacion", 100) >= PESO_MINIMO_COLOCACION][:3]
        fig, axes = plt.subplots(1, len(principales), figsize=(8.5, 2.9), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, mk in zip(axes, principales):
            j = gap_series[mk]
            ax.plot(j.index, j["idx_sell_out"], color=VERDE, lw=1.2, label="Evacuación (sell-out)")
            ax.plot(j.index, j["idx_sell_in"], color=NARANJA, lw=1.2, label="Colocación (sell-in)")
            ax.set_title(mk, loc="left", fontsize=9); ax.grid(alpha=.15)
        axes[0].set_ylabel("Unidades, índice base 100"); axes[0].legend(frameon=False, fontsize=7.5)
        G["brecha"] = png(fig, "brecha")

    return G


# ---------------------------------------------------------------- html

CSS = """
:root{box-sizing:border-box;--bg:#fff;--fg:#0f172a;--muted:#64748b;--line:#e2e8f0;--accent:#1d4ed8;
--card:#f8fafc;--obs:#0369a1;--obsbg:#f0f9ff;--dec:#15803d;--decbg:#f0fdf4;--ale:#b45309;--alebg:#fffbeb}
@media(prefers-color-scheme:dark){:root{--bg:#0b1120;--fg:#e2e8f0;--muted:#94a3b8;--line:#1e293b;
--accent:#60a5fa;--card:#111827;--obs:#38bdf8;--obsbg:#0c1a2b;--dec:#4ade80;--decbg:#052e16;
--ale:#fbbf24;--alebg:#1c1917}}
*,*::before,*::after{box-sizing:inherit}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);line-height:1.65;font-size:16px;
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:2.5rem 1.25rem 4rem}
header{border-bottom:3px solid var(--accent);padding-bottom:1rem;margin-bottom:1.5rem}
.eyebrow{color:var(--accent);font-size:.75rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;margin:0 0 .4rem}
h1{font-size:1.55rem;margin:0 0 .4rem;line-height:1.25}
.sub{color:var(--muted);font-size:.88rem;margin:0}
section{margin-top:3rem}
.n{display:block;font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);margin-bottom:.3rem}
h2{font-size:1.25rem;margin:0 0 .6rem;padding-bottom:.4rem;border-bottom:2px solid var(--line)}
h3{font-size:1rem;margin:1.7rem 0 .45rem}
p{margin:0 0 .85rem}
.lead{font-size:1.02rem;color:var(--muted)}
figure{margin:1.2rem 0 1.4rem}
figure img{max-width:100%;height:auto;display:block}
figcaption{color:var(--muted);font-size:.79rem;margin-top:.4rem}
.nota{border-radius:7px;padding:.8rem 1rem;margin:1.1rem 0;border-left:3px solid}
.nota .et{display:block;font-size:.68rem;font-weight:800;letter-spacing:.09em;text-transform:uppercase;margin-bottom:.3rem}
.nota p{margin:0}
.obs{border-color:var(--obs);background:var(--obsbg)}.obs .et{color:var(--obs)}
.dec{border-color:var(--dec);background:var(--decbg)}.dec .et{color:var(--dec)}
.ale{border-color:var(--ale);background:var(--alebg)}.ale .et{color:var(--ale)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.6rem;margin:1.3rem 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.7rem .8rem}
.kpi .v{font-size:1.3rem;font-weight:700;color:var(--accent);line-height:1.1}
.kpi .l{font-size:.73rem;color:var(--muted);margin-top:.22rem}
nav{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:.9rem 1.1rem;margin:1.4rem 0}
nav ol{margin:0;padding-left:1.2rem;font-size:.88rem}
nav li{margin-bottom:.25rem}
nav a{color:var(--fg);text-decoration:none}
nav a:hover{color:var(--accent)}
.scroll{overflow-x:auto;margin:1rem 0}
table{border-collapse:collapse;width:100%;font-size:.86rem;min-width:430px}
th,td{text-align:left;padding:.45rem .6rem;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;background:var(--card);white-space:nowrap}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.gana td{font-weight:700}
footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line);color:var(--muted);font-size:.79rem}
"""


ORDEN_MODELOS = ["SARIMA", "Prophet", "Holt-Winters", "XGBoost", "Random Forest", "Red neuronal"]
ORDEN_ESTRATEGIAS = {"Agregado": 0, "Bottom-up": 1, "Panel global": 2}
NOMBRE_ESTRATEGIA = {"Agregado": "Serie total", "Bottom-up": "Por serie", "Panel global": "Modelo único"}


def tabla_resultados(res, esc):
    """
    Resultados ordenados por modelo y estrategia. En negrita, la mejor estrategia
    de cada modelo; resaltada, la fila del mejor modelo de todos; la columna de
    posicion permite ver de inmediato el orden general.
    """
    r = res[res.escenario == esc].copy()
    r["_m"] = r.modelo.map(lambda m: ORDEN_MODELOS.index(m) if m in ORDEN_MODELOS else 99)
    r["_e"] = r.estrategia.map(ORDEN_ESTRATEGIAS).fillna(9)
    r["mejor_del_modelo"] = r.groupby("modelo").MAPE.transform("min") == r.MAPE
    r["pos"] = r.MAPE.rank(method="min").astype(int)
    peor_min = r.MAPE_peor_ventana.min()
    r = r.sort_values(["_m", "_e"])
    filas = []
    modelo_prev = None
    for x in r.itertuples():
        b = lambda t, cond: f"<b>{t}</b>" if cond else t
        celda_mod = x.modelo if x.modelo != modelo_prev else ""
        modelo_prev = x.modelo
        filas.append(
            f'<tr class="{"gana" if x.pos == 1 else ""}"><td>{b(celda_mod, True)}</td>'
            f'<td>{NOMBRE_ESTRATEGIA.get(x.estrategia, x.estrategia)}</td>'
            f'<td class="num">{b(num(x.MAPE,2) + "%", x.mejor_del_modelo)}'
            + (f' <span style="color:var(--muted)">± {num(x.desv_semillas,2)}</span>'
               if "desv_semillas" in r and pd.notna(getattr(x, "desv_semillas", np.nan)) else "")
            + '</td>'
            f'<td class="num">{b(num(x.MAPE_peor_ventana,2) + "%", x.MAPE_peor_ventana == peor_min)}</td>'
            f'<td class="num">{x.pos}</td></tr>')
    return ('<div class="scroll"><table><tr><th>Modelo</th><th>Estrategia</th>'
            '<th class="num">MAPE</th><th class="num">Peor ventana</th><th class="num">Posición</th></tr>'
            + "".join(filas) + '</table></div>'
            '<p style="font-size:.8rem;color:var(--muted)">En negrita, la mejor estrategia de cada modelo y la '
            'peor ventana más baja; resaltada, la fila del mejor modelo. La posición ordena los modelos por MAPE. '
            'En la red neuronal, el error es el promedio de diez inicializaciones y el valor ± su dispersión.</p>')


def construir_html(res, pred, val, shap, resid, clus, n_marcas, ks, gap, G, cob_marca):
    rs, rm = res[res.escenario == "SKU"], res[res.escenario == "Marca"]
    g_sku, g_mar = rs.iloc[0], rm.iloc[0]
    ml_mar = rm[~rm.modelo.map(es_linea_base)].iloc[0]    # el mejor de los tres modelos de ML
    nml = f"{ml_mar.modelo} {ml_mar.estrategia.lower()}"
    lbs = rm[rm.modelo.map(es_linea_base)]
    lb_mar = lbs.iloc[0]                                   # la linea base mas precisa
    # La mas estable puede ser otra: la consistencia se compara contra ella
    lb_cons = lbs.sort_values("MAPE_peor_ventana").iloc[0]
    otra_lb = lbs[lbs.modelo != lb_mar.modelo].iloc[0] if (lbs.modelo != lb_mar.modelo).any() else None
    dif = abs(ml_mar.MAPE - lb_mar.MAPE)
    empate = dif < UMBRAL_EMPATE
    gana_lb = (not empate) and lb_mar.MAPE < ml_mar.MAPE
    nombre_lb = f"{lb_mar.modelo} {lb_mar.estrategia.lower()}"

    # Desempeno por ventana: consistencia y efecto de la longitud de la evaluacion
    pm = pred[pred.escenario == "Marca"].assign(
        ape=lambda d: (d.pred - d.real).abs() / d.real * 100)
    def _sel(r):
        return pm[(pm.estrategia == r.estrategia) & (pm.modelo == r.modelo)]
    por_v_lb = _sel(lb_mar).groupby("ventana")["ape"].mean()
    por_v_ml = _sel(ml_mar).groupby("ventana")["ape"].mean()
    n_v = int(pm["ventana"].max())
    mitad = n_v // 2
    rec_lb = por_v_lb[por_v_lb.index > mitad].mean()
    rec_ml = por_v_ml[por_v_ml.index > mitad].mean()
    v_peor_lb = int(por_v_lb.idxmax())
    ini_v = pm.groupby("ventana")["mes"].min()
    gana_ml_ventanas = int((por_v_ml < por_v_lb).sum())

    from experimento_sensibilidad import XGB_GLOBAL
    prof = XGB_GLOBAL["max_depth"]
    v_ini, v_fin = val.attrs.get("ventana", (None, None))
    desde = val[val.profundidad >= prof]
    rango_val = desde.validacion.max() - desde.validacion.min()
    tr_ini = val.loc[val.profundidad == prof, "entrenamiento"].iloc[0]
    tr_fin = val.entrenamiento.iloc[-1]
    v_menor = val.loc[val.profundidad < prof, "validacion"]
    v_elegida = val.loc[val.profundidad == prof, "validacion"].iloc[0]

    imp = shap.abs().mean().sort_values(ascending=False)
    imp_rel = (imp / imp.sum() * 100)
    top3 = [NOMBRES_VARIABLE.get(c, c) for c in imp.index[:3]]
    peso_rezagos = imp_rel[[c for c in imp.index if c.startswith(("lag_", "ma_", "nivel"))]].sum()
    peso_epis = imp_rel[[c for c in imp.index if c in ("covid_confinamiento", "rebote_omicron")]].sum()
    peso_cal = imp_rel[[c for c in imp.index if c in ("mes_num", "sin_anual", "cos_anual",
                       "sin_semestral", "cos_semestral", "temporada_1", "temporada_2")]].sum()

    from scipy import stats
    p_norm = stats.shapiro(resid.values)[1]
    kbest = G["_kbest"]
    sil_best = clus.silueta.max()
    sil_3 = clus.loc[clus.k == 3, "silueta"].iloc[0] if (clus.k == 3).any() else np.nan

    gap_res, gap_anual, gap_series, gap_ctx = gap
    t_gap = ""
    if gap_res is not None:
        t_gap = "".join(
            f'<tr><td>{r["Marca"]}</td><td class="num">{num(r["Brecha mediana (pp)"],1)}</td>'
            f'<td class="num">{num(r["Razon 12m final"],3)}</td>'
            f'<td class="num">{num(r["Correlacion interanual"],3)}</td>'
            f'<td class="num">{num(r["Meses con sobrecolocacion (%)"],1)}%</td></tr>'
            for _, r in (gap_res[gap_res["Principal"]] if "Principal" in gap_res
                         else gap_res).iterrows())

    pdp_vars = [NOMBRES_VARIABLE.get(c, c) for c in G["_pdp_vars"]]

    # Las demas lineas base, cada una en su mejor estrategia
    otras = (lbs[lbs.modelo != lb_mar.modelo].sort_values("MAPE").drop_duplicates("modelo"))
    otras = otras[otras.MAPE > ml_mar.MAPE]
    if len(otras):
        nombres = " y ".join(otras.modelo) if len(otras) <= 2 else ", ".join(otras.modelo)
        difs = " y ".join(num(x - ml_mar.MAPE, 2) for x in otras.MAPE)
        frente_otra = (f" Frente a {nombres}, {ml_mar.modelo} tiene {difs} puntos menos de error "
                       f"medio, respectivamente.")
    else:
        frente_otra = ""
    nombre_cons = f"{lb_cons.modelo} {lb_cons.estrategia.lower()}"
    if ml_mar.MAPE_peor_ventana < lb_cons.MAPE_peor_ventana:
        consistencia = (
            f" {ml_mar.modelo} es además el más consistente: su peor ventana registra "
            f"{num(ml_mar.MAPE_peor_ventana,2)}% de error, frente a {num(lb_cons.MAPE_peor_ventana,2)}% "
            f"de la línea base más estable, {nombre_cons}.")
    else:
        consistencia = (
            f" En consistencia, en cambio, la línea base más estable es {nombre_cons}: su peor "
            f"ventana registra {num(lb_cons.MAPE_peor_ventana,2)}% de error, frente a "
            f"{num(ml_mar.MAPE_peor_ventana,2)}% de {ml_mar.modelo}. Ningún modelo domina en los dos criterios.")
    if empate:
        conclusion_oe5 = (
            f"A nivel de marca, el mejor modelo de Machine Learning, {nml}, alcanza la misma precisión media que la línea base más "
            f"fuerte, {nombre_lb}: {num(ml_mar.MAPE,2)}% frente a {num(lb_mar.MAPE,2)}%. La "
            f"diferencia, de {num(dif,2)} puntos, es menor que la variación de los modelos de Machine Learning entre "
            f"ejecuciones, por lo que se trata de un empate técnico." + consistencia + frente_otra)
    elif gana_lb:
        conclusion_oe5 = (
            f"A nivel de marca, la línea base más fuerte, {nombre_lb}, supera al modelo de Machine "
            f"Learning: {num(lb_mar.MAPE,2)}% frente a {num(ml_mar.MAPE,2)}%, una diferencia de "
            f"{num(dif,2)} puntos. El resultado es consistente con Helmini et al. (2024): una mayor "
            f"complejidad no garantiza por sí sola un mejor desempeño." + frente_otra)
    else:
        conclusion_oe5 = (
            f"A nivel de marca, el mejor modelo de Machine Learning, {nml}, supera a la línea base más fuerte, {nombre_lb}: "
            f"{num(ml_mar.MAPE,2)}% frente a {num(lb_mar.MAPE,2)}%, una diferencia de {num(dif,2)} "
            f"puntos." + consistencia + frente_otra)

    return f"""<!DOCTYPE html>
<html lang="es"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Resultados del modelo — Trabajo Integrador</title>
<style>{CSS}</style>
</head><body><div class="wrap">

<header>
<p class="eyebrow">Universidad del Valle · Maestría en Analítica e Inteligencia de Negocios</p>
<h1>Resultados del modelo: por qué el trabajo se resuelve a nivel de marca</h1>
<p class="sub">Alejandro Arroyave Velásquez · Director: Orlando Joaqui Barandica</p>
</header>

<p class="lead">Este documento presenta los resultados del OE3, OE4 y OE5. Compara el desempeño
de los modelos en dos niveles de desagregación, el de SKU y el de marca, con el mismo protocolo
de evaluación, explica por qué se adopta el nivel de marca y deja documentado lo que ocurre en
el otro.</p>

<div class="kpis">
<div class="kpi"><div class="v">{num(g_mar.MAPE,2)}%</div><div class="l">MAPE del mejor modelo<br>a nivel de marca</div></div>
<div class="kpi"><div class="v">{int(g_mar.meses_historia)}</div><div class="l">meses de historia<br>a nivel de marca</div></div>
<div class="kpi"><div class="v">{int(g_mar.series)}</div><div class="l">marcas en el panel</div></div>
<div class="kpi"><div class="v">36</div><div class="l">meses de evaluación<br>fuera de muestra</div></div>
</div>

<nav><ol>
<li><a href="#s1">Por qué marca y no SKU</a></li>
<li><a href="#s2">Resultados a nivel de marca</a></li>
<li><a href="#s3">De dónde viene la diferencia entre los modelos</a></li>
<li><a href="#s4">Qué aprende el modelo de Machine Learning</a></li>
<li><a href="#s5">Diagnóstico de la línea base</a></li>
<li><a href="#s6">Agrupación de marcas por perfil estacional</a></li>
<li><a href="#s7">Colocación frente a evacuación (OE3)</a></li>
<li><a href="#s8">Conclusiones</a></li>
</ol></nav>

<p>Protocolo común a todo el documento: origen móvil con seis ventanas de seis meses, el horizonte
declarado en la propuesta, para un total de 36 meses de evaluación fuera de muestra. Los modelos
se reajustan en cada origen y el de Machine Learning predice de forma recursiva, alimentando sus
rezagos con sus propias predicciones. La variable objetivo son las unidades, no el valor, para
excluir el efecto de la inflación. {descripcion()}.</p>

<section>
<span class="n">Sección 1</span>
<h2 id="s1">Por qué marca y no SKU</h2>

<p>El trabajo se planteó inicialmente a nivel de código de producto. Se evaluaron ambos niveles
con el mismo protocolo, y la elección se apoya en tres criterios, el primero de los cuales es
independiente de cualquier resultado.</p>

<h3>Criterio de negocio</h3>
<p>Las estrategias comerciales, el presupuesto y la planeación de la compañía se definen por marca,
no por SKU. Un pronóstico que no se alinea con la unidad en que se toman las decisiones no se
usa. La marca es además el agrupador común entre el panel y el ERP, de modo que es el único nivel
en que el OE3 puede resolverse. La penetración de mercado por SKU es una pregunta distinta, de
surtido y distribución, que queda fuera del alcance de este trabajo.</p>

<h3>Criterio de datos</h3>
<div class="scroll"><table>
<tr><th></th><th>Nivel SKU</th><th>Nivel de marca</th></tr>
<tr><td>Series en el panel</td><td class="num">{int(g_sku.series)}</td><td class="num">{int(g_mar.series)}</td></tr>
<tr><td>Historia disponible</td><td class="num">{int(g_sku.meses_historia)} meses</td><td class="num">{int(g_mar.meses_historia)} meses</td></tr>
<tr><td>Continuidad</td><td>Se fractura en 2018 por la recodificación</td><td>Continua: la maestra une ambas codificaciones</td></tr>
<tr><td>Rotación</td><td>Los códigos nacen y se descontinúan</td><td>Estable</td></tr>
<tr><td>Cruce con el ERP</td><td>No disponible</td><td>Disponible</td></tr>
</table></div>

{OBS("A nivel de SKU la serie solo puede arrancar en 2018, porque el proveedor recodificó sus productos sin reconstruir la historia y la mayoría de los códigos no cruza ese corte. A nivel de marca el catálogo maestro une ambas codificaciones, y la historia disponible se multiplica por más de dos.")}

<h3>Criterio de desempeño</h3>
{figura(G['niveles'], 'MAPE por estrategia y modelo en ambos niveles, con el mismo protocolo de evaluación.')}

<p>A nivel de SKU el mejor resultado es {g_sku.modelo} {g_sku.estrategia.lower()} con
{num(g_sku.MAPE,2)}%. A nivel de marca, {g_mar.modelo} {g_mar.estrategia.lower()} con
{num(g_mar.MAPE,2)}%.</p>

{DEC("El trabajo se resuelve a nivel de marca. La elección se justifica primero por el criterio de negocio y por la disponibilidad del cruce con el ERP, que son independientes del desempeño. Los resultados a nivel de SKU se conservan como análisis de sensibilidad del diseño experimental.")}

{ALE("El desempeño relativo de los modelos depende del nivel de desagregación. A nivel de SKU hay más series y más rotación, lo que modifica cuál estrategia resulta mejor. Este documento no presenta el nivel de marca como el que favorece a un modelo en particular, sino como el que corresponde al problema de negocio.")}
</section>

<section>
<span class="n">Sección 2</span>
<h2 id="s2">Resultados a nivel de marca</h2>

{tabla_resultados(res, "Marca")}

{OBS(conclusion_oe5)}

<h3>El resultado depende del periodo evaluado</h3>
{figura(G['ventanas'], 'MAPE de cada modelo en cada una de las ventanas de evaluación. Tonos azules: líneas base; cálidos y verdes: Machine Learning.')}

{OBS(f"{ml_mar.modelo} es mejor que {lb_mar.modelo} en {gana_ml_ventanas} de las {n_v} ventanas. La peor ventana de {lb_mar.modelo} es la que inicia en {mes_es(ini_v[v_peor_lb])}, con {num(por_v_lb[v_peor_lb],2)}% de error; la de {ml_mar.modelo} llega a {num(por_v_ml.max(),2)}%. Para planear inventario importa más evitar el error grande ocasional que ganar unas décimas en los periodos tranquilos.")}

{ALE(f"Evaluadas solo las {n_v - mitad} ventanas más recientes, {lb_mar.modelo} registra {num(rec_lb,2)}% y {ml_mar.modelo} {num(rec_ml,2)}%. El resultado de una evaluación corta depende del periodo particular que cubre. Por eso este trabajo usa {n_v} ventanas: mide la capacidad de los modelos para enfrentar distintos regímenes del mercado, no su comportamiento en un periodo aislado.")}

<h3>Pronóstico frente a valor real</h3>
{figura(G['pronostico'], ('Total del segmento en unidades, expresado como índice. ' if anon.ACTIVA else 'Total del segmento en unidades. ') + 'Cada tramo azul es el pronóstico de una ventana de seis meses; la banda es un intervalo empírico del 80% derivado de los errores de backtesting por horizonte.')}

<p>El intervalo se construye con los errores observados en la evaluación y no con supuestos de
distribución, por lo que refleja la incertidumbre efectiva del modelo y es directamente útil para
planear inventario de seguridad.</p>

<h3>Error según el horizonte</h3>
{figura(G['horizonte'], 'MAPE promedio según los meses hacia adelante.')}
<p>El error del mes uno es el de un pronóstico operativo; el del mes seis, el de una planeación de
producción. Que un modelo sea mejor en el agregado no implica que lo sea en todos los horizontes,
y esta gráfica permite elegir el modelo según el uso.</p>

<h3>Residuos a lo largo del tiempo</h3>
{figura(G['residuos'], 'Error porcentual mensual. Valores positivos indican sobreestimación.')}
<p>Un modelo bien calibrado distribuye sus errores sin patrón. Una racha de errores del mismo signo
indica un cambio de nivel que el modelo tarda en incorporar.</p>
</section>

<section>
<span class="n">Sección 3</span>
<h2 id="s3">De dónde viene la diferencia entre los modelos</h2>

<p>Dos explicaciones complementarias. La primera ya se vio en la sección anterior: la diferencia
entre los modelos aparece en los cambios de nivel. Prophet y Holt-Winters proyectan la tendencia y
la estacionalidad estimadas hasta el origen, y cuando el nivel cambia tardan varios periodos en
ajustarse. Los modelos de Machine Learning reaccionan al último dato observado a través de sus rezagos.</p>

<p>La segunda es la complejidad que el volumen de datos permite. La curva de validación es la
versión empírica del compromiso entre sesgo y varianza: muestra el error de XGBoost en
entrenamiento y en validación a medida que aumenta la complejidad.</p>

{figura(G['validacion'], f'Error del modelo global de XGBoost a nivel de marca según la profundidad de los árboles. Validación a un paso sobre los {CORTE_VALIDACION} meses previos al periodo de evaluación' + (f', de {mes_es(v_ini)} a {mes_es(v_fin)}.' if v_ini is not None else '.'))}

{OBS(f"A partir de profundidad {prof}, el error de validación varía apenas {num(rango_val,2)} puntos entre todas las profundidades probadas, mientras el error de entrenamiento cae de {num(tr_ini,2)}% a {num(tr_fin,2)}%. La complejidad adicional no mejora la generalización: solo aumenta la capacidad del modelo para memorizar la muestra. Con {int(g_mar.series)} marcas, el volumen de datos no permite aprovechar árboles más profundos." + (f" Por debajo de profundidad {prof} el modelo sí pierde capacidad: con {int(val.loc[val.profundidad < prof, 'profundidad'].max())} el error de validación sube a {num(v_menor.iloc[-1],2)}%." if len(v_menor) else ""))}

{DEC(f"Se fija la profundidad en {prof}, la más simple entre las que alcanzan el mismo desempeño de validación. Es un criterio de parsimonia: entre modelos equivalentes se prefiere el de menor complejidad, que es menos propenso al sobreajuste y más fácil de interpretar.")}

{ALE("La ventana de validación termina antes de la primera ventana de evaluación, de modo que el hiperparámetro se elige sin usar ningún dato del periodo con el que después se evalúa el modelo. La curva usa error a un paso, el estándar para diagnosticar complejidad; sus valores no son comparables con los del backtesting recursivo de la sección anterior.")}
</section>

<section>
<span class="n">Sección 4</span>
<h2 id="s4">Qué aprende el modelo de Machine Learning</h2>

<p>El marco teórico justifica XGBoost en parte por su interpretabilidad. Los valores SHAP lo
demuestran: descomponen cada predicción en la contribución de cada variable.</p>

{figura(G['shap'], 'Contribución de las diez variables más influyentes. A la derecha, cada punto es una observación coloreada según el valor de la variable.')}

{OBS(f"Las tres variables más influyentes son {', '.join(top3)}. Las variables de historia de la propia serie, rezagos y medias móviles, explican el {num(peso_rezagos,1)}% de la contribución total; las de calendario el {num(peso_cal,1)}%; y los episodios extraordinarios el {num(peso_epis,1)}%.")}

<h3>Dependencia parcial</h3>
{figura(G['pdp'], 'Efecto marginal de las dos variables más influyentes sobre la predicción, promediando las demás.')}
<p>Muestra cómo cambia la demanda proyectada al variar {pdp_vars[0].lower()} y
{pdp_vars[1].lower() if len(pdp_vars) > 1 else ''}, manteniendo el resto constante. Es la lectura
más directa para el área comercial.</p>
</section>

<section>
<span class="n">Sección 5</span>
<h2 id="s5">Diagnóstico de la línea base</h2>

{figura(G['qq'], f'Residuos de {lb_mar.modelo}, la línea base más fuerte, sobre la serie total' + (', como porcentaje del nivel medio.' if anon.ACTIVA else ', en unidades.'))}

{OBS(f"La prueba de Shapiro-Wilk sobre los residuos arroja p = {num(p_norm,4)}. " + ("No se rechaza la normalidad, de modo que los intervalos teóricos del modelo son razonables." if p_norm > 0.05 else "Se rechaza la normalidad: los residuos tienen colas más pesadas que una normal. Los intervalos teóricos del modelo subestimarían la incertidumbre, lo que justifica usar intervalos empíricos derivados del backtesting, como se hizo en la sección 2."))}

<h3>Estabilidad del comportamiento entre periodos</h3>
{figura(G['ks'], 'Distribución acumulada de la variación mensual en unidades, antes y después de cada corte.')}

{OBS(f"La prueba de Kolmogorov-Smirnov rechaza que la dinámica mensual sea igual antes y después de 2018 (p = {num(ks['2018']['p'],3)}). La diferencia no está en el crecimiento medio, que es prácticamente nulo en ambos periodos, sino en la volatilidad: la desviación de la variación mensual pasa de {num(ks['2018']['desv_a'],3)} a {num(ks['2018']['desv_b'],3)}.")}

{OBS(f"El cambio no se explica solo por la pandemia. Excluyendo 2020 a 2022, la volatilidad desde 2023 ({num(ks['sin_pandemia']['desv_post'],3)}) sigue siendo mayor que la anterior a 2018 ({num(ks['sin_pandemia']['desv_pre'],3)}), con p = {num(ks['sin_pandemia']['p_lev_pre_post'],3)} en la prueba de Levene. En cambio, 2018 y 2019 no se distinguen del periodo reciente (p = {num(ks['sin_pandemia']['p_1819_post'],3)}): el régimen actual del mercado empieza en 2018.")}

{DEC("Se conserva la historia completa para estimar el nivel y la estacionalidad, que son estables entre periodos y que el modelo estima mejor con más datos. La incertidumbre, en cambio, se calibra con los errores del periodo reciente: por eso los intervalos de la sección 2 se construyen empíricamente desde el backtesting, que cubre solo el régimen actual, y no desde los residuos de toda la serie, que la subestimarían.")}
</section>

<section>
<span class="n">Sección 6</span>
<h2 id="s6">Agrupación de marcas por perfil estacional</h2>

<p>El análisis exploratorio agrupó las series en tres perfiles estacionales sin justificar el número
de grupos. Las curvas de codo y de silueta permiten fijarlo con un criterio.</p>

{figura(G['clusters'], f'Criterios para elegir el número de grupos sobre los perfiles estacionales de {n_marcas} marcas.')}

{DEC(f"La silueta alcanza su máximo con {kbest} grupos ({num(sil_best,3)}). " + (f"Con tres grupos, el valor usado hasta ahora, la silueta es {num(sil_3,3)}. " if not np.isnan(sil_3) else "") + ("Se confirma el número de grupos usado." if kbest == 3 else f"Se ajusta el número de grupos a {kbest}."))}
</section>

<section>
<span class="n">Sección 7</span>
<h2 id="s7">Colocación frente a evacuación (OE3)</h2>

{('<p>Brecha entre lo que la compañía coloca en el canal y lo que el consumidor compra, sobre las marcas presentes en ambas fuentes y con el mismo universo de canales.</p>' + figura(G['brecha'], 'Unidades indexadas al primer año común. Una colocación sostenida por encima de la evacuación indica acumulación de inventario en el canal.') + f'<div class="scroll"><table><tr><th>Marca</th><th class="num">Brecha mediana (pp)</th><th class="num">Razón 12 meses</th><th class="num">Correlación interanual</th><th class="num">Meses con sobrecolocación</th></tr>{t_gap}</table></div>' + OBS('La razón a doce meses compara lo colocado con lo evacuado en el último año: un valor mayor que uno indica que el canal recibió más de lo que vendió. Es la medida más estable de la brecha, porque no depende de meses aislados con colocación casi nula.')) if 'brecha' in G else ALE('No fue posible calcular la brecha. Verifica que el archivo de colocación y la maestra estén en la carpeta.')}
</section>

<section>
<span class="n">Sección 8</span>
<h2 id="s8">Conclusiones</h2>

{DEC("El nivel de análisis es la marca, por criterio de negocio y por ser el único que permite el cruce con el ERP.")}
{DEC("La variable objetivo son las unidades. La serie en valor incorpora la inflación, y lo que el trabajo proyecta es demanda.")}
{DEC(f"La ventana es la historia completa disponible a nivel de marca, {int(g_mar.meses_historia)} meses. El corte en 2018 solo aplica al nivel de SKU, por la fractura de los códigos.")}
{DEC(conclusion_oe5)}
{DEC(f"La evaluación usa {n_v} ventanas de seis meses. Con menos ventanas el resultado depende del periodo particular evaluado y puede invertirse, como se documenta en la sección 2.")}
{ALE("El desempeño relativo de los modelos es sensible al nivel de desagregación, a la ventana y a la variable objetivo. Las configuraciones alternativas se reportan como análisis de sensibilidad y no se usan para elegir la configuración principal, que se fijó por criterio de negocio.")}
</section>

<footer>
Generado por <code>generar_informe_modelo.py</code> a partir de los resultados de
<code>modelo_definitivo.py</code>. Cobertura del panel de marcas: {num(cob_marca*100,1)}% de las unidades.
</footer>

</div></body></html>"""


PANEL_MARCA = None


def main():
    global PANEL_MARCA
    print("Cargando resultados del modelo...")
    res, pred = cargar_resultados()

    print("Preparando el panel de marcas...")
    PANEL_MARCA, cob = panel_marca()

    print("Calculando curva de validacion...")
    val = curva_validacion(PANEL_MARCA)

    print("Calculando SHAP y dependencia parcial...")
    modelo, X = modelo_interpretable(PANEL_MARCA)
    shap = valores_shap(modelo, X)

    print("Diagnostico de residuos y Kolmogorov-Smirnov...")
    rm_ = res[(res.escenario == "Marca") & res.modelo.map(es_linea_base)].sort_values("MAPE")
    resid = residuos_linea_base(PANEL_MARCA, rm_.iloc[0].modelo if len(rm_) else "Prophet")
    ks = pruebas_ks(PANEL_MARCA)

    print("Agrupamiento por perfil estacional...")
    clus, n_marcas = agrupamiento(PANEL_MARCA)

    print("Brecha colocacion frente a evacuacion...")
    gap = brecha()

    print("Generando graficos...")
    G = graficos(res, pred, val, shap, X, modelo, resid, clus, ks, gap[2])

    print("Construyendo el documento...")
    html = construir_html(res, pred, val, shap, resid, clus, n_marcas, ks, gap, G, cob)
    DIR_SALIDAS.mkdir(exist_ok=True)
    SALIDA.write_text(html, encoding="utf-8")
    print(f"\nListo: {SALIDA} ({len(html)//1024} KB)")


if __name__ == "__main__":
    main()
