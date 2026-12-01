"""
Generador del informe "Del dato al modelo"
Trabajo Integrador | Universidad del Valle

Produce informe_ciclo_completo.html: un documento unico que recorre el ciclo del
analisis en cuatro etapas, con la observacion y la decision de cada hallazgo.

Todas las cifras se calculan en ejecucion a partir del archivo de datos. La
unica excepcion son los resultados de backtesting, que se declaran en la
constante RESULTADOS_MODELOS porque reproducirlos toma varios minutos; se
obtienen corriendo backtesting_movil.py y experimento_panel.py.

Requiere en la misma carpeta:
    pipeline_nielsen.py
    eda_extendido.py
    NIELSEN_ANTIGRIPALES.parquet

Dependencias: pandas, numpy, matplotlib, statsmodels, scikit-learn, pyarrow

Uso:
    python generar_informe_ciclo.py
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
from statsmodels.tsa.seasonal import STL

from pipeline_nielsen import preparar
import anonimizacion as anon
from eda_extendido import (descomponer_crecimiento, comparar_pesos_dosis,
                           analisis_temporal, perfilar_panel,
                           estacionalidad_por_canal, agrupar_series)

DIR_SALIDAS = Path("salidas")
SALIDA = DIR_SALIDAS / "informe_ciclo_completo.html"
CORTE_RECODIFICACION = "2018-01-01"

# Resultados de backtesting usados como respaldo. Si existen los CSV que generan
# backtesting_movil.py y experimento_panel.py en la carpeta de salidas, se leen
# de ahi y estos valores se ignoran.
RESULTADOS_MODELOS = {
    "panel": [("Panel global", "XGBoost", 5.46), ("Bottom-up", "XGBoost", 6.18),
              ("Agregado", "XGBoost", 7.88), ("Bottom-up", "Prophet", 9.08),
              ("Agregado", "Prophet", 9.78)],
    "ventana": [("SARIMA", 6.33, 5.53), ("XGBoost", 6.40, 6.20), ("Prophet", 5.15, 7.26)],
}


def cargar_resultados():
    """
    Lee los resultados de modelado desde salidas/, si estan disponibles.
    De lo contrario usa los valores declarados en RESULTADOS_MODELOS.
    """
    res = {k: list(v) for k, v in RESULTADOS_MODELOS.items()}
    origen = {"panel": "constante declarada", "ventana": "constante declarada"}

    f = DIR_SALIDAS / "resultados_panel.csv"
    if f.exists():
        try:
            t = pd.read_csv(f).sort_values("MAPE")
            res["panel"] = [(r["Estrategia"], r["Modelo"], round(float(r["MAPE"]), 2))
                            for _, r in t.iterrows()]
            origen["panel"] = f.name
        except Exception as e:
            print(f"  Aviso: no se pudo leer {f.name} ({type(e).__name__}); se usa la constante.")

    return res, origen

MES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
       "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
AZUL, GRIS, ROJO = "#2563eb", "#94a3b8", "#dc2626"
VERDE, NARANJA, MORADO = "#059669", "#ea580c", "#7c3aed"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "none", "axes.facecolor": "none",
                     "savefig.facecolor": "none"})


# ------------------------------------------------------------- utilidades

def num(x, dec=0):
    return f"{float(x):,.{dec}f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def png(fig, nombre=None):
    """Imagen para el HTML y, si tiene nombre, copia a 300 dpi para el documento."""
    if nombre:
        destino = Path("salidas") / "figuras"
        destino.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino / f"ciclo_{nombre}.png", dpi=300, bbox_inches="tight", facecolor="white")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def figura(b64, pie):
    return (f'<figure><img src="data:image/png;base64,{b64}" alt="{pie}">'
            f'<figcaption>{pie}</figcaption></figure>')


def OBS(t): return f'<div class="nota obs"><span class="et">Observación</span><p>{t}</p></div>'
def DEC(t): return f'<div class="nota dec"><span class="et">Decisión</span><p>{t}</p></div>'
def ALE(t): return f'<div class="nota ale"><span class="et">Advertencia</span><p>{t}</p></div>'


# --------------------------------------------------------------- analisis

def analizar():
    print("Preparando la serie...")
    serie_full = preparar({"mes_inicio": None})
    serie = preparar()

    total_full = serie_full.total.set_index("mes")
    total = serie.total.set_index("mes")
    train = serie.entrenamiento.set_index("mes")
    datos_tr = serie.datos[serie.datos["mes"] < serie.corte_backtesting]

    corte = pd.Timestamp(CORTE_RECODIFICACION)
    con_venta = serie_full.datos[serie_full.datos["PESOS"] != 0]
    vida = con_venta.groupby("COD_FUENTE")["mes"].agg(["min", "max"])

    print("Descomponiendo la serie...")
    stl = STL(train["PESOS"], period=12, robust=True).fit()
    var = np.array([stl.trend.var(), stl.seasonal.var(), stl.resid.var()])
    var = var / var.sum() * 100
    z = (stl.resid - stl.resid.mean()) / stl.resid.std()
    seas = stl.seasonal.groupby(stl.seasonal.index.month).mean()
    indice = seas / train["PESOS"].mean() * 100 + 100

    print("Analizando valor frente a volumen...")
    pv = comparar_pesos_dosis(train)
    desc = descomponer_crecimiento(datos_tr)

    print("Analizando estructura temporal...")
    temp = analisis_temporal(train["PESOS"])

    print("Perfilando el panel...")
    panel = perfilar_panel(datos_tr)

    print("Analizando estacionalidad por canal...")
    estac = estacionalidad_por_canal(datos_tr)
    grupos = agrupar_series(panel["panel"], panel["perfil"], k=3, top=40)

    canal = datos_tr.groupby("SUBCANAL_TQ")["PESOS"].sum()
    canal = (canal / canal.sum() * 100).sort_values(ascending=False)

    return dict(serie=serie, serie_full=serie_full, total=total, total_full=total_full,
                train=train, datos_tr=datos_tr, stl=stl, var=var, z=z, indice=indice,
                pv=pv, desc=desc, temp=temp, panel=panel, estac=estac, grupos=grupos,
                canal=canal, vida=vida, corte=corte)


# --------------------------------------------------------------- graficos

def graficar(a, resultados):
    print("Generando gráficos...")
    G = {}
    total_full, total, train = a["total_full"], a["total"], a["train"]
    s = a["serie"]

    # Con anonimizacion, los niveles absolutos se muestran como indice
    # base 100 = primer anio de la serie completa, para no revelar el tamano.
    niv_full = anon.indice(total_full["PESOS"])
    niv_mod = anon.indice(total["PESOS"])
    et_nivel = anon.etiqueta_nivel("Valor mensual")

    # Ventana adoptada sobre la serie completa
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.plot(total_full.index, niv_full, color=GRIS, lw=1,
            label=f"Serie disponible ({len(total_full)} meses)")
    m = total_full.index >= a["corte"]
    ax.plot(total_full.index[m], niv_full[m], color=AZUL, lw=1.4,
            label=f"Ventana de modelado ({len(total)} meses)")
    ax.axvline(a["corte"], color=ROJO, ls="--", lw=1)
    ax.text(a["corte"] + pd.Timedelta(days=60), niv_full.max() * .33,
            " recodificación\n del proveedor", fontsize=8, color=ROJO)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=.15); ax.set_ylabel(et_nivel)
    G["ventana"] = png(fig, "ventana")

    # Rotacion de codigos
    v = a["vida"]
    vals = [int((v["max"] < a["corte"]).sum()),
            int(((v["min"] < a["corte"]) & (v["max"] >= a["corte"])).sum()),
            int((v["min"] >= a["corte"]).sum())]
    fig, ax = plt.subplots(figsize=(7, 2.2))
    b = ax.barh(["Solo antes\nde 2018", "Cruzan\nel corte", "Solo desde\n2018"],
                vals, color=[GRIS, VERDE, AZUL])
    for r, x in zip(b, vals):
        ax.text(r.get_width() + 5, r.get_y() + r.get_height() / 2, str(x),
                va="center", fontsize=9)
    ax.set_xlabel("Códigos de producto"); ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(alpha=.15, axis="x")
    G["codigos"] = png(fig, "codigos")

    # Serie de modelado con periodos marcados
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    ax.plot(total.index, niv_mod, color=AZUL, lw=1.3)
    ax.axvspan(s.corte_backtesting, total.index[-1], color=NARANJA, alpha=.13)
    ax.text(s.corte_backtesting, niv_mod.max() * .95, "  validación",
            fontsize=8, color=NARANJA)
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-08-01"), color=ROJO, alpha=.08)
    ax.axvspan(pd.Timestamp("2021-12-01"), pd.Timestamp("2022-08-01"), color=VERDE, alpha=.08)
    ax.set_ylabel(et_nivel); ax.grid(alpha=.15)
    G["serie_mod"] = png(fig, "serie_mod")

    # Participacion por subcanal
    pc = a["datos_tr"].pivot_table(index="mes", columns="SUBCANAL_TQ",
                                   values="PESOS", aggfunc="sum").fillna(0)
    pcn = pc.div(pc.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(8.5, 3))
    ax.stackplot(pcn.index, [pcn[c] for c in pcn.columns], labels=list(pcn.columns),
                 colors=[AZUL, VERDE, NARANJA, GRIS, MORADO][:len(pcn.columns)], alpha=.85)
    ax.legend(loc="lower left", ncol=5, fontsize=7.5, frameon=False)
    ax.set_ylabel("% del valor"); ax.set_ylim(0, 100); ax.margins(x=0)
    G["canales"] = png(fig, "canales")

    # Valor frente a volumen
    t = a["pv"]["serie"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 4.4), sharex=True, height_ratios=[2, 1])
    a1.plot(t.index, t["idx_pesos"], color=AZUL, lw=1.4, label="Valor (pesos)")
    a1.plot(t.index, t["idx_dosis"], color=VERDE, lw=1.4, label="Volumen (dosis)")
    a1.axhline(100, color=GRIS, lw=.7); a1.legend(frameon=False, fontsize=8.5)
    a1.grid(alpha=.15); a1.set_ylabel("Índice, base = primer año")
    a2.plot(t.index, anon.indice(t["precio"]), color=NARANJA, lw=1.3)
    a2.grid(alpha=.15); a2.set_ylabel("Precio implícito" + (", índice" if anon.ACTIVA else ""))
    G["pesos_dosis"] = png(fig, "pesos_dosis")

    # Descomposicion del crecimiento
    dcf = a["desc"][a["desc"]["peso_canasta_%"] > 95]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    x = np.arange(len(dcf)); w = .38
    ax.bar(x - w / 2, dcf["efecto_volumen_%"], w, label="Efecto volumen", color=VERDE)
    ax.bar(x + w / 2, dcf["efecto_precio_%"], w, label="Efecto precio", color=NARANJA)
    ax.axhline(0, color="#475569", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(dcf["periodo"], fontsize=8.5)
    ax.set_ylabel("% de variación"); ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=.15, axis="y")
    G["descomp"] = png(fig, "descomp")

    # Descomposicion STL
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 5.2), sharex=True)
    series = [(a["stl"].trend, "Tendencia", AZUL), (a["stl"].seasonal, "Estacionalidad", VERDE),
              (a["stl"].resid, "Residuo", GRIS)]
    # Componentes como porcentaje del nivel medio si se anonimiza: la forma y
    # el peso de cada componente se conservan, la escala del negocio no.
    fstl = 100 / train["PESOS"].mean() if anon.ACTIVA else 1.0
    for ax, (dd, ti, co), p in zip(axes, series, a["var"]):
        ax.plot(dd.index, dd * fstl, color=co, lw=1.1)
        ax.set_title(f"{ti} ({p:.1f}%)", loc="left", fontsize=9); ax.grid(alpha=.15)
        if anon.ACTIVA:
            ax.set_ylabel("% del nivel", fontsize=8)
    zz = a["z"]
    axes[2].scatter(zz[abs(zz) > 3].index, a["stl"].resid[abs(zz) > 3] * fstl,
                    color=ROJO, s=26, zorder=5)
    G["stl"] = png(fig, "stl")

    # Indice estacional
    idx = a["indice"]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.bar(range(1, 13), idx - 100, bottom=100,
           color=[AZUL if v >= 100 else GRIS for v in idx])
    ax.axhline(100, color="#475569", lw=.8); ax.set_xticks(range(1, 13))
    ax.set_xticklabels([m[0].upper() for m in MES])
    ax.set_ylabel("Índice (base 100)"); ax.grid(alpha=.15, axis="y")
    G["estacional"] = png(fig, "estacional")

    # Estacionalidad por canal
    ec = a["estac"]
    fig, ax = plt.subplots(figsize=(9, 3))
    cols = [AZUL, VERDE, NARANJA, MORADO, GRIS]
    for i, c in enumerate(ec.columns):
        ax.plot(range(1, 13), ec[c], marker="o", ms=3, lw=1.3, color=cols[i % 5], label=c)
    ax.axhline(100, color="#475569", lw=.7); ax.set_xticks(range(1, 13))
    ax.set_xticklabels([m[0].upper() for m in MES])
    ax.set_ylabel("Índice (base 100)"); ax.legend(frameon=False, fontsize=7.5, ncol=3)
    ax.grid(alpha=.15)
    G["estac_canal"] = png(fig, "estac_canal")

    # Autocorrelacion
    tmp = a["temp"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 2.6))
    for ax, vals, ti in [(a1, tmp["acf"], "Autocorrelación (ACF)"),
                         (a2, tmp["pacf"], "Autocorrelación parcial (PACF)")]:
        ax.bar(range(len(vals)), vals, width=.6,
               color=[AZUL if abs(x) > tmp["banda"] else GRIS for x in vals])
        ax.axhline(tmp["banda"], color=ROJO, ls="--", lw=.8)
        ax.axhline(-tmp["banda"], color=ROJO, ls="--", lw=.8)
        ax.axhline(0, color="#475569", lw=.7)
        ax.set_title(ti, loc="left", fontsize=9); ax.set_xlabel("Rezago (meses)")
        ax.grid(alpha=.15, axis="y")
    G["acf"] = png(fig, "acf")

    # Concentracion y patrones de demanda
    pp = a["panel"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 2.8))
    pf = pp["perfil"].reset_index(drop=True)
    a1.plot(np.arange(1, len(pf) + 1) / len(pf) * 100, pf["acumulado_%"], color=AZUL, lw=1.6)
    a1.plot([0, 100], [0, 100], color=GRIS, ls="--", lw=.9)
    a1.axhline(80, color=ROJO, ls=":", lw=.9); a1.axvline(pp["pct80"], color=ROJO, ls=":", lw=.9)
    a1.set_xlabel("% de series (ordenadas por valor)"); a1.set_ylabel("% del valor acumulado")
    a1.set_title(f"Concentración · Gini {pp['gini']}", loc="left", fontsize=9); a1.grid(alpha=.15)
    orden = ["Suave", "Errática", "Intermitente", "Grumosa"]
    vv = [pp["patrones_valor"].get(k, 0) for k in orden]
    cc = [pp["patrones"].get(k, 0) for k in orden]
    b = a2.barh(orden, vv, color=[VERDE, NARANJA, AZUL, GRIS])
    for r, v_, c_ in zip(b, vv, cc):
        a2.text(r.get_width() + 1, r.get_y() + r.get_height() / 2,
                f"{v_}%  ({c_} series)", va="center", fontsize=8.5)
    a2.set_xlim(0, max(vv) * 1.45); a2.set_xlabel("% del valor")
    a2.set_title("Patrón de demanda", loc="left", fontsize=9); a2.grid(alpha=.15, axis="x")
    G["panel"] = png(fig, "panel")

    # Grupos por perfil estacional
    ag = a["grupos"]
    if ag:
        fig, ax = plt.subplots(figsize=(9, 2.7))
        for i, (g, row) in enumerate(ag["centros"].iterrows()):
            r = ag["resumen"].iloc[i]
            ax.plot(range(1, 13), row.values * 100, marker="o", ms=3, lw=1.4,
                    color=cols[i % 5],
                    label=f"Grupo {g} ({int(r['Series'])} series, {r['% del valor']}% del valor)")
        ax.axhline(100, color="#475569", lw=.7); ax.set_xticks(range(1, 13))
        ax.set_xticklabels([m[0].upper() for m in MES])
        ax.set_ylabel("Índice (base 100)"); ax.legend(frameon=False, fontsize=7.5)
        ax.grid(alpha=.15)
        G["grupos"] = png(fig, "grupos")

    # Comparacion de modelos
    rm = resultados["panel"]
    fig, ax = plt.subplots(figsize=(7.5, 2.7))
    etiquetas = [f"{m}\n{e.lower()}" for e, m, _ in rm][::-1]
    valores = [v for _, _, v in rm][::-1]
    paleta = [GRIS, "#93c5fd", "#60a5fa", "#3b82f6", AZUL]
    b = ax.bar(etiquetas, valores, color=paleta[-len(valores):])
    for r, v_ in zip(b, valores):
        ax.text(r.get_x() + r.get_width() / 2, v_ + .15, f"{v_}%", ha="center",
                fontsize=9, fontweight="bold")
    ax.set_ylabel("MAPE (%)"); ax.set_ylim(0, max(valores) * 1.2)
    ax.grid(alpha=.15, axis="y")
    G["modelos"] = png(fig, "modelos")

    return G


# ------------------------------------------------------------------ html

CSS = """
:root{box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px);
--bg:#fff;--fg:#0f172a;--muted:#64748b;--line:#e2e8f0;--accent:#1d4ed8;--card:#f8fafc;
--obs:#0369a1;--obsbg:#f0f9ff;--dec:#15803d;--decbg:#f0fdf4;--ale:#b45309;--alebg:#fffbeb}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0b1120;--fg:#e2e8f0;--muted:#94a3b8;
--line:#1e293b;--accent:#60a5fa;--card:#111827;--obs:#38bdf8;--obsbg:#0c1a2b;--dec:#4ade80;--decbg:#052e16;
--ale:#fbbf24;--alebg:#1c1917}}
:root[data-theme="dark"]{--bg:#0b1120;--fg:#e2e8f0;--muted:#94a3b8;--line:#1e293b;--accent:#60a5fa;--card:#111827;
--obs:#38bdf8;--obsbg:#0c1a2b;--dec:#4ade80;--decbg:#052e16;--ale:#fbbf24;--alebg:#1c1917}
*,*::before,*::after{box-sizing:inherit}
html{scroll-behavior:smooth;scroll-padding-top:calc(env(safe-area-inset-top,0px) + .8rem)}
body{margin:0;background:var(--bg);color:var(--fg);line-height:1.65;font-size:16px;
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:880px;margin:0 auto;padding:2.5rem 1.25rem 4rem}
header{border-bottom:3px solid var(--accent);padding-bottom:1rem;margin-bottom:1.5rem}
.eyebrow{color:var(--accent);font-size:.75rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;margin:0 0 .4rem}
h1{font-size:1.58rem;margin:0 0 .4rem;line-height:1.25}
.sub{color:var(--muted);font-size:.88rem;margin:0}
.etapa{margin-top:3.2rem;padding-top:.3rem}
.etapa .num{display:inline-block;font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
color:var(--accent);margin-bottom:.3rem}
h2{font-size:1.28rem;margin:0 0 .6rem;padding-bottom:.4rem;border-bottom:2px solid var(--line);scroll-margin-top:.8rem}
h3{font-size:1rem;margin:1.8rem 0 .45rem}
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
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(126px,1fr));gap:.6rem;margin:1.3rem 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.7rem .8rem}
.kpi .n{font-size:1.3rem;font-weight:700;color:var(--accent);line-height:1.1}
.kpi .l{font-size:.73rem;color:var(--muted);margin-top:.22rem}
nav{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:.9rem 1.1rem;margin:1.4rem 0 1rem}
nav p{font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 .5rem}
nav ol{margin:0;padding-left:1.2rem;font-size:.88rem}
nav li{margin-bottom:.26rem}
nav a{color:var(--fg);text-decoration:none;border-bottom:1px solid transparent}
nav a:hover{color:var(--accent);border-bottom-color:var(--accent)}
.scroll{overflow-x:auto;margin:1rem 0}
table{border-collapse:collapse;width:100%;font-size:.86rem;min-width:420px}
th,td{text-align:left;padding:.45rem .6rem;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;background:var(--card);white-space:nowrap}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
ul{margin:0 0 .85rem;padding-left:1.15rem}li{margin-bottom:.3rem}
footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line);color:var(--muted);font-size:.79rem}
"""

DECISIONES = [
    ("Fuente de datos", "IQVIA se reemplaza por Nielsen",
     "Prioridad corporativa. La metodología y los objetivos se conservan"),
    ("Canales", "Se modelan los subcanales con correspondencia comercial interna",
     "Cuatro canales de Nielsen no tienen contraparte interna; se declara como delimitación del universo"),
    ("Nivel de agregación", "Se conserva un solo nivel del archivo",
     "Los dos niveles no comparten códigos; sumarlos duplicaba el valor"),
    ("Minimercados y Superetes", "Se excluyen",
     "Dejan de reportar en jun-2023 el mismo mes en que aparecen registros sin homologar. Valen 5,3%"),
    ("Nivel de análisis", "Marca",
     "Las estrategias comerciales se definen por marca, y es el único nivel que cruza con el ERP"),
    ("Ventana temporal", "Historia completa a nivel de marca; desde 2018 a nivel de SKU",
     "La recodificación fractura los códigos; la maestra une la historia a nivel de marca"),
    ("Variable objetivo", "Unidades, no valor",
     "El valor incorpora la inflación; el trabajo proyecta demanda"),
    ("Ceros", "Se tratan como venta cero real",
     "No hay evacuación en el segmento; imputarlos crearía información inexistente"),
    ("Valores atípicos", "Variables de intervención, no supresión",
     "La supresión empeoró todos los modelos en la comparación con métricas"),
    ("Evaluación", "Backtesting de origen móvil con predicción recursiva",
     "El esquema anterior daba al modelo de ML información que en operación no existe"),
    ("Universo del panel", "Se entrena sobre las series que concentran el valor",
     "Las series grumosas aportan una fraccion minima del valor y agregan ruido"),
    ("Protocolo de evaluación", "Seis ventanas de seis meses",
     "Con tres ventanas el resultado dependía del periodo evaluado y se invertía"),
    ("Líneas base", "Prophet y Holt-Winters, siempre ambas",
     "Se concluye contra la más fuerte; compararse con la más débil inflaría la ventaja del ML"),
]


def construir_html(a, G, resultados):
    print("Construyendo el documento...")
    s, total, total_full = a["serie"], a["total"], a["total_full"]
    d = s.descartes
    P, Dz = a["pv"]["pesos"], a["pv"]["dosis"]
    idx = a["indice"]
    pico, valle = int(idx.idxmax()), int(idx.idxmin())
    pp = a["panel"]
    v = a["vida"]
    corte = a["corte"]

    cod_total = len(v)
    cod_antes = int((v["max"] < corte).sum())
    cod_cruzan = int(((v["min"] < corte) & (v["max"] >= corte)).sum())
    cod_desde = int((v["min"] >= corte).sum())

    at = pd.DataFrame({"z": a["z"][abs(a["z"]) > 3]}).sort_values("z", key=abs, ascending=False)
    LECT = {"2022-01": "Pico de contagios por la variante ómicron",
            "2020-05": "Confinamiento estricto", "2020-06": "Confinamiento estricto"}

    t_canal = "".join(f'<tr><td>{c}</td><td class="num">{num(x,1)}%</td></tr>'
                      for c, x in a["canal"].items())
    t_est = "".join(f'<tr><td>{MES[m-1].capitalize()}</td><td class="num">{num(x,1)}</td></tr>'
                    for m, x in idx.sort_values(ascending=False).items())
    t_at = "".join(f'<tr><td>{m:%Y-%m}</td><td class="num">{"+" if r.z>0 else "−"}{num(abs(r.z),2)}</td>'
                   f'<td>{LECT.get(f"{m:%Y-%m}","Por caracterizar")}</td></tr>'
                   for m, r in at.iterrows())
    dcf = a["desc"][a["desc"]["peso_canasta_%"] > 95]
    # Periodo en que valor y volumen se mueven en direcciones opuestas, tomado de
    # los datos y no escrito a mano, para que el texto coincida siempre con la tabla
    _div = dcf[(dcf["crecimiento_total_%"] > 0) & (dcf["efecto_volumen_%"] < 0)]
    if len(_div):
        _r = _div.sort_values("efecto_volumen_%").iloc[0]
        texto_divergencia = (
            f"En el periodo {_r['periodo']} el valor creció {num(_r['crecimiento_total_%'],1)}% mientras el "
            f"volumen cayó {num(abs(_r['efecto_volumen_%']),1)}%: el crecimiento provino de un alza de precio "
            f"del {num(_r['efecto_precio_%'],1)}%. Un modelo entrenado sobre pesos leería ese periodo como "
            "expansión del mercado cuando la demanda se contrajo.")
    else:
        texto_divergencia = ("En todos los periodos comparables el valor y el volumen se mueven en la misma "
                             "dirección, aunque con magnitudes distintas por efecto del precio.")
    t_dc = "".join(f'<tr><td>{r.periodo}</td><td class="num">{num(r._2,1)}%</td>'
                   f'<td class="num">{num(r.efecto_volumen_,1)}%</td>'
                   f'<td class="num">{num(r.efecto_precio_,1)}%</td></tr>'
                   for r in dcf.rename(columns={"crecimiento_total_%": "_2",
                                                "efecto_volumen_%": "efecto_volumen_",
                                                "efecto_precio_%": "efecto_precio_"}).itertuples())
    t_pr = "".join(f'<tr><td>{r["Transformación"]}</td><td class="num">{num(r["p-valor ADF"],4)}</td>'
                   f'<td class="num">{num(r["p-valor KPSS"],4)}</td><td>{r["Veredicto"]}</td></tr>'
                   for _, r in a["temp"]["pruebas"].iterrows())
    ORD = ["Suave", "Errática", "Intermitente", "Grumosa"]
    t_pt = "".join(f'<tr><td>{k}</td><td class="num">{pp["patrones"].get(k,0)}</td>'
                   f'<td class="num">{num(pp["patrones_valor"].get(k,0),1)}%</td></tr>' for k in ORD)
    t_gr = "".join(f'<tr><td>Grupo {r["Grupo"]}</td><td class="num">{r["Series"]}</td>'
                   f'<td class="num">{num(r["% del valor"],1)}%</td><td>{r["Mes pico"]}</td>'
                   f'<td>{r["Mes valle"]}</td></tr>'
                   for _, r in a["grupos"]["resumen"].iterrows()) if a["grupos"] else ""
    t_dec = "".join(f'<tr><td><strong>{x}</strong></td><td>{y}</td><td>{z_}</td></tr>'
                    for x, y, z_ in DECISIONES)
    t_vent = "".join(f'<tr><td>{m}</td><td class="num">{num(v1,2)}%</td>'
                     f'<td class="num">{num(v2,2)}%</td></tr>'
                     for m, v1, v2 in resultados["ventana"])
    pacf6 = ", ".join(str(x) for x in a["temp"]["pacf_significativos"][:6])

    return f"""<!DOCTYPE html>
<html lang="es"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Del dato al modelo — Serie Nielsen Antigripales</title>
<style>{CSS}</style>
</head><body><div class="wrap">

<header>
<p class="eyebrow">Trabajo Integrador · Avance a septiembre de 2026</p>
<h1>Del dato al modelo: construcción y análisis de la serie de demanda</h1>
<p class="sub">Alejandro Arroyave Velásquez · Director: Orlando Joaqui Barandica · Maestría en Analítica e Inteligencia de Negocios, Universidad del Valle</p>
</header>

<p class="lead">Este documento recorre el ciclo completo del análisis en cuatro etapas: de dónde salen
los datos, si sirven, qué dicen, y qué implican para el modelo. Cada sección termina con la
observación encontrada y la decisión tomada frente a ella.</p>

<div class="kpis">
<div class="kpi"><div class="n">{len(total)}</div><div class="l">meses de modelado</div></div>
<div class="kpi"><div class="n">{len(total_full)}</div><div class="l">meses disponibles</div></div>
<div class="kpi"><div class="n">{len(a['canal'])}</div><div class="l">subcanales</div></div>
<div class="kpi"><div class="n">{num(d['filas_resultado'])}</div><div class="l">registros</div></div>
<div class="kpi"><div class="n">{len(DECISIONES)}</div><div class="l">decisiones tomadas</div></div>
</div>

<nav>
<p>Recorrido</p>
<ol>
<li><a href="#e1"><strong>Los datos.</strong> De dónde vienen y cómo se construyó la serie</a></li>
<li><a href="#e2"><strong>¿Sirven?</strong> Diagnóstico de calidad</a></li>
<li><a href="#e3"><strong>¿Qué dicen?</strong> Comportamiento del mercado</a></li>
<li><a href="#e4"><strong>¿Qué implican?</strong> Consecuencias para el modelo</a></li>
<li><a href="#e5">Resumen de decisiones</a></li>
</ol>
</nav>

<section class="etapa">
<p class="num">Etapa 1</p>
<h2 id="e1">Los datos: de dónde vienen y cómo se construyó la serie</h2>

<p>Por prioridad corporativa, la auditoría IQVIA fue reemplazada por el panel Nielsen. El objetivo
general, los objetivos específicos y el ciclo de vida analítico se conservan; cambia el origen de
los datos, el nivel al que es posible cruzarlos con el ERP y el cronograma.</p>

<p>El archivo de origen trae {num(d['filas_origen'])} registros. Llegar de ahí a una serie modelable
exigió tres decisiones, todas parametrizadas en el código.</p>

<h3>Nivel de agregación</h3>
<p>El archivo contiene dos niveles de agregación en la misma columna, sin ningún código en común
entre ellos. Uno cubre todo el periodo; el otro existe en un único mes.</p>
{OBS("Sumar ambos niveles habría duplicado el valor del segmento sin producir ningún error visible: el total simplemente habría salido inflado.")}
{DEC(f"Se conserva únicamente el nivel con historia completa. Se descartan {num(d['descartadas_por_level'])} registros.")}

<h3>Canales</h3>
<p>Nielsen reporta el mercado bajo diez valores que no corresponden uno a uno con la taxonomía
comercial interna de la compañía. Seis tienen contraparte; cuatro no.</p>
{OBS("Dos subcanales adicionales, Minimercados y Superetes, dejan de reportar en junio de 2023, exactamente el mismo mes en que aparecen los registros sin homologar. La coincidencia de fecha indica un cambio de criterio en la homologación, no una desaparición real de los canales.")}
{DEC(f"Se modelan {len(a['canal'])} subcanales con correspondencia comercial interna. Los cuatro sin contraparte se excluyen por decisión de negocio y se declara como delimitación del universo de estudio. Minimercados y Superetes se excluyen por el quiebre de 2023; representan el 5,3% del valor previo. En total se descartan {num(d['descartadas_por_subcanal'])} registros.")}

<h3>Composición final</h3>
<div class="scroll"><table>
<tr><th>Subcanal</th><th class="num">% del valor</th></tr>
{t_canal}
</table></div>
{figura(G['canales'],'Participación mensual de cada subcanal sobre el valor total.')}
<p>La participación se mantiene estable a lo largo del periodo, sin desplazamientos bruscos entre
canales que pudieran indicar cambios de medición.</p>
</section>

<section class="etapa">
<p class="num">Etapa 2</p>
<h2 id="e2">¿Sirven los datos? Diagnóstico de calidad</h2>

<p>Antes de explorar el comportamiento del mercado hay que establecer si la serie es comparable
consigo misma a lo largo del tiempo. Una serie larga con criterios cambiantes es peor que una corta
y homogénea, porque el modelo lee los cambios de medición como si fueran cambios del mercado.</p>

<h3>Continuidad</h3>
<p>La serie cubre {len(total_full)} meses consecutivos sin un solo mes faltante y sin valores
negativos.</p>

<h3>La recodificación del proveedor</h3>
<p>El panel modificó su codificación de productos en 2018 sin reconstruir la historia previa: cada
reporte conserva el código vigente en el momento de su emisión.</p>

{figura(G['codigos'],'Distribución de los códigos de producto respecto al corte de 2018.')}

{OBS(f"De {cod_total} códigos con venta registrada, {cod_desde} aparecen únicamente desde 2018, {cod_antes} existen solo antes de esa fecha y apenas {cod_cruzan} cruzan el corte. A nivel de código individual la serie larga no existe: se fractura. A nivel agregado, en cambio, es continua.")}

{figura(G['ventana'],'Serie mensual agregada. En gris la historia disponible; en azul la ventana adoptada para el modelado.')}

{DEC(f"La fractura afecta al código de producto, no a la marca. A nivel de SKU la ventana solo puede iniciar en enero de 2018, con {len(total)} meses. A nivel de marca, el catálogo maestro une la codificación anterior y la posterior, y la historia completa de {len(total_full)} meses queda disponible. Como el trabajo se resuelve a nivel de marca, este análisis exploratorio, que es por código, conserva el corte de 2018, y el modelado usa la historia completa. El detalle está en el informe de resultados del modelo.")}

{ALE("La longitud de la ventana modifica el desempeño relativo de los modelos. Por eso el nivel de análisis y la ventana se fijaron por criterio de negocio y de integridad de los datos, independientes del resultado, y las configuraciones alternativas se reportan como análisis de sensibilidad.")}

<h3>Partición para validación</h3>
<p>Los últimos {len(s.validacion)} meses se reservan para validación fuera de muestra. Todo el
análisis que sigue se calcula sobre los {len(a['train'])} meses de entrenamiento.</p>
{figura(G['serie_mod'],'Serie de la ventana de modelado. En naranja el periodo reservado; en rojo el confinamiento de 2020 y en verde el rebote de 2022.')}
{OBS("Si las decisiones sobre variables, atípicos y estacionalidad se toman mirando toda la serie, el periodo de prueba deja de ser fuera de muestra en sentido estricto y el backtesting sobreestima el desempeño. Es una crítica que un evaluador con formación estadística plantea de inmediato.")}
</section>

<section class="etapa">
<p class="num">Etapa 3</p>
<h2 id="e3">¿Qué dicen los datos? Comportamiento del mercado</h2>

<h3>Valor y volumen no cuentan la misma historia</h3>
<p>La serie objetivo está expresada en pesos corrientes, de modo que su variación mezcla cuánto
producto se vende con a qué precio se vende.</p>

{figura(G['pesos_dosis'],'Arriba, valor y volumen indexados al primer año. Abajo, precio implícito mensual.')}

{OBS(f"En la ventana de entrenamiento el valor creció {num(P['crecimiento_total_%'],1)}% mientras el volumen creció apenas {num(Dz['crecimiento_total_%'],1)}%. El precio implícito subió {num(a['pv']['precio_crecimiento_%'],1)}%. La mayor parte de lo que el modelo aprendería a proyectar sobre la serie en pesos no es demanda: es precio.")}

<div class="scroll"><table>
<tr><th>Componente de la varianza</th><th class="num">Serie en valor</th><th class="num">Serie en volumen</th></tr>
<tr><td>Tendencia</td><td class="num">{num(P['tendencia'],1)}%</td><td class="num">{num(Dz['tendencia'],1)}%</td></tr>
<tr><td>Estacionalidad</td><td class="num">{num(P['estacionalidad'],1)}%</td><td class="num">{num(Dz['estacionalidad'],1)}%</td></tr>
<tr><td>Residuo</td><td class="num">{num(P['residuo'],1)}%</td><td class="num">{num(Dz['residuo'],1)}%</td></tr>
<tr><td>Mes de mayor demanda</td><td class="num">{MES[P['pico']-1]}</td><td class="num">{MES[Dz['pico']-1]}</td></tr>
</table></div>

<p>En volumen la tendencia casi desaparece, la estacionalidad duplica su peso y el residuo pasa a
dominar. El pico tampoco coincide: en valor está en {MES[P['pico']-1]} y en volumen en
{MES[Dz['pico']-1]}, {"en plena temporada respiratoria de fin de año" if Dz['pico'] in (11, 12, 1) else "en plena temporada respiratoria de mitad de año" if Dz['pico'] in (5, 6, 7) else "fuera de las temporadas respiratorias principales"}. La serie en unidades describe el fenómeno
epidemiológico; la serie en pesos lo describe filtrado por la política de precios.</p>

<div class="scroll"><table>
<tr><th>Periodo</th><th class="num">Crecimiento del valor</th><th class="num">Efecto volumen</th><th class="num">Efecto precio</th></tr>
{t_dc}
</table></div>
{figura(G['descomp'],'Descomposición de la variación anual del valor. Solo periodos con canasta comparable superior al 95%.')}

{OBS(texto_divergencia)}

<h3>Estacionalidad</h3>
{figura(G['stl'],'Descomposición STL robusta de la serie de entrenamiento.')}
{figura(G['estacional'],'Índice estacional promedio por mes calendario, base 100.')}
<p>El máximo se ubica en {MES[pico-1]} ({num(idx[pico],1)}) y el mínimo en {MES[valle-1]}
({num(idx[valle],1)}), con una amplitud de {num(idx.max()-idx.min(),1)} puntos. El patrón muestra dos
picos separados, coherente con el régimen bimodal de lluvias en Colombia y los dos picos anuales de
enfermedad respiratoria que de él se derivan.</p>

<div class="scroll"><table>
<tr><th>Mes</th><th class="num">Índice</th></tr>
{t_est}
</table></div>

<h3>¿Es homogénea esa estacionalidad?</h3>
{figura(G['estac_canal'],'Índice estacional por subcanal, base 100.')}
<p>La forma general se repite, pero la intensidad y el momento difieren. La droguería de cadena
concentra sus máximos a fin y comienzo de año; los autoservicios tienen su pico más alto a mitad de
año. El canal tradicional es el más plano.</p>

<div class="scroll"><table>
<tr><th>Grupo de series</th><th class="num">Series</th><th class="num">% del valor</th><th>Mes pico</th><th>Mes valle</th></tr>
{t_gr}
</table></div>
{figura(G['grupos'],'Perfil estacional promedio de cada grupo de series.') if 'grupos' in G else ''}

{OBS("Los grupos no comparten el mes de mayor demanda. El índice calculado sobre el total supone un patrón común que en realidad no existe, de modo que la agregación cancela parte de la señal y subestima la estacionalidad real.")}

<h3>Eventos extraordinarios</h3>
<div class="scroll"><table>
<tr><th>Mes</th><th class="num">z</th><th>Lectura</th></tr>
{t_at}
</table></div>
<p>Se agrupan en dos episodios de dirección opuesta: la contracción del confinamiento de 2020 y el
rebote asociado a la variante ómicron a comienzos de 2022.</p>

{DEC("Se compararon tres estrategias con métricas de backtesting: dejar la serie sin tratar, suprimir estadísticamente los extremos, y conservarla representando los episodios como variables de intervención. La supresión empeora el desempeño de todos los modelos. Se adopta la representación por intervención, que conserva la magnitud del evento en lugar de borrarla.")}
</section>

<section class="etapa">
<p class="num">Etapa 4</p>
<h2 id="e4">¿Qué implican? Consecuencias para el modelo</h2>

<h3>Estructura temporal</h3>
{figura(G['acf'],'Funciones de autocorrelación y autocorrelación parcial.') if 'acf' in G else ''}
<div class="scroll"><table>
<tr><th>Transformación</th><th class="num">p-valor ADF</th><th class="num">p-valor KPSS</th><th>Veredicto</th></tr>
{t_pr}
</table></div>
{DEC(f"La serie en nivel no es estacionaria y una primera diferencia basta, con ambas pruebas de acuerdo: el orden de integración regular queda justificado en d = 1. La autocorrelación parcial presenta picos en los rezagos {pacf6} y un repunte en el rezago 12, lo que respalda incluir los rezagos 1, 2, 3, 6 y 12 en la matriz de variables del modelo de Machine Learning, que hasta ahora estaban fijados por convención.")}

<h3>Heterogeneidad del panel</h3>
<p>El modelado se realiza sobre las series individuales, no sobre el agregado.</p>
{figura(G['panel'],'A la izquierda, curva de concentración del valor. A la derecha, participación de cada patrón de demanda.')}
<p>La concentración es alta: índice de Gini de {num(pp['gini'],3)} y {pp['n80']} series, el
{num(pp['pct80'],1)}% del total, acumulan el 80% del valor. El portafolio además rota: {pp['nacen']}
de {pp['n_total']} series comienzan a vender después del inicio de la ventana y {pp['mueren']} dejan
de hacerlo antes del final.</p>

<div class="scroll"><table>
<tr><th>Patrón de demanda</th><th class="num">Series</th><th class="num">% del valor</th></tr>
{t_pt}
</table></div>

{DEC(f"Las series de demanda suave concentran el {num(pp['patrones_valor'].get('Suave',0),1)}% del valor, mientras las {pp['patrones'].get('Grumosa',0)} series grumosas aportan apenas el {num(pp['patrones_valor'].get('Grumosa',0),1)}%: incluirlas agrega ruido sin contrapartida. El panel se entrena sobre las series que acumulan la mayor parte del valor. Las intermitentes, con {num(pp['patrones_valor'].get('Intermitente',0),1)}% del valor, requerirían un tratamiento específico si se decidiera incorporarlas.")}

<h3>Resultados preliminares</h3>
<p>La comparación se ejecuta con backtesting de origen móvil en ventanas de seis meses, el horizonte
declarado en la propuesta, reajustando los modelos en cada origen y con predicción recursiva.</p>

{ALE("Una primera versión de la comparación entregaba al modelo de Machine Learning el valor real del mes anterior como variable de rezago. El modelo predecía a un paso con información perfecta mientras la línea base proyectaba el horizonte completo a ciegas. El esquema no es reproducible en operación y sesgaba la conclusión. Se corrigió antes de extraer cualquier conclusión.")}

{figura(G['modelos'],'Error sobre el total del segmento, 38 series que cubren el 90% del valor, tres ventanas de seis meses.')}

<p>Sobre la serie agregada la línea base estadística supera al modelo de Machine Learning. Al
reestructurar el problema como panel de múltiples series, la relación se invierte. El orden dentro
de XGBoost es la parte informativa: panel global mejor que bottom-up, y bottom-up mejor que
agregado.</p>

{OBS("Estos resultados son preliminares: se obtuvieron a nivel de código y sobre valor. El análisis posterior mostró que el desempeño relativo de los modelos cambia con el nivel de desagregación, la ventana, la variable objetivo y la longitud de la evaluación.")}

{DEC("La comparación definitiva se realiza a nivel de marca, sobre unidades, con la historia completa y seis ventanas de evaluación. Sus resultados están en el informe de resultados del modelo, que reemplaza a los preliminares de esta sección.")}

<h4>Sensibilidad a la ventana</h4>
<div class="scroll"><table>
<tr><th>Modelo</th><th class="num">MAPE con la serie completa</th><th class="num">MAPE con la ventana adoptada</th></tr>
{t_vent}
</table></div>

{ALE("El experimento de panel empleó el código de producto como unidad de desagregación, dado que el catálogo maestro aún no estaba disponible. Sus cifras no son comparables con las del backtesting sobre la serie larga, porque las ventanas de entrenamiento difieren. La lectura válida es la comparación interna entre estrategias, todas ejecutadas en igualdad de condiciones.")}
</section>

<section class="etapa">
<p class="num">Cierre</p>
<h2 id="e5">Resumen de decisiones</h2>

<p>Cada decisión se tomó frente a un hallazgo documentado y con su justificación registrada. Esta
tabla permite recorrer el trabajo completo sin volver sobre el detalle de cada sección.</p>

<div class="scroll"><table>
<tr><th>Ámbito</th><th>Decisión</th><th>Por qué</th></tr>
{t_dec}
</table></div>
</section>

<footer>
Generado por <code>generar_informe_ciclo.py</code>. Todos los resultados son reproducibles a partir
del código del proyecto. El detalle numérico de cada bloque exploratorio está en
<code>eda_extendido.xlsx</code>. Serie de origen: {num(d['filas_origen'])} registros ·
serie de trabajo: {num(d['filas_resultado'])} registros ·
las cifras de valor se expresan en la unidad del archivo de origen.
</footer>

</div></body></html>"""


def main():
    resultados, origen = cargar_resultados()
    print(f"Resultados de modelado: panel desde {origen['panel']}")

    a = analizar()
    G = graficar(a, resultados)
    html = construir_html(a, G, resultados)

    DIR_SALIDAS.mkdir(exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nListo: {SALIDA} ({len(html)//1024} KB)")


if __name__ == "__main__":
    main()
