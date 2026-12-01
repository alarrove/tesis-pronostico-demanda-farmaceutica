"""
Generador del informe de sensibilidad
Trabajo Integrador | Universidad del Valle

Produce salidas/informe_sensibilidad.html, pensado para proyectarse durante la
sustentacion. Responde de forma directa la pregunta que un jurado hara sobre
cada decision de diseno: "y si hubieran hecho otra cosa?".

Organizacion:
  1. Respuesta corta: en cuantas configuraciones se sostiene la conclusion.
  2. Una tarjeta por pregunta, con el ganador y si la conclusion cambia.
  3. Matriz completa de resultados.
  4. Consistencia: el peor error de cada familia de modelos.
  5. Como responder: por que la configuracion se eligio sin mirar estos resultados.

Requiere haber ejecutado antes experimento_sensibilidad.py.

Uso:
    python generar_informe_sensibilidad.py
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

from linea_base import es_linea_base
import rutas  # noqa: F401  configura la salida en UTF-8 en Windows

DIR_SALIDAS = Path("salidas")
SALIDA = DIR_SALIDAS / "informe_sensibilidad.html"

AZUL, NARANJA, GRIS = "#2563eb", "#ea580c", "#94a3b8"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "none", "axes.facecolor": "none",
                     "savefig.facecolor": "none"})

COLUMNAS = [(e, m) for m in ["SARIMA", "Prophet", "Holt-Winters", "XGBoost", "Random Forest", "Red neuronal"]
            for e in (["Agregado", "Bottom-up"] if m in ("SARIMA", "Prophet", "Holt-Winters")
                      else ["Agregado", "Bottom-up", "Panel global"])]
NOMBRE_ESTRATEGIA = {"Agregado": "serie total", "Bottom-up": "por serie", "Panel global": "modelo único"}

# Diferencia de MAPE por debajo de la cual se declara empate tecnico. XGBoost
# varia algunas decimas entre equipos y versiones de las librerias.
UMBRAL_EMPATE = 0.25


def num(x, dec=2):
    return f"{float(x):,.{dec}f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def png(fig, nombre=None):
    """Imagen para el HTML y, si tiene nombre, copia a 300 dpi para el documento."""
    if nombre:
        destino = Path("salidas") / "figuras"
        destino.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino / f"sens_{nombre}.png", dpi=300, bbox_inches="tight", facecolor="white")
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=140, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


# Textos de presentacion con ortografia completa. Los del CSV vienen sin tildes
# porque se generan desde un archivo .py; aqui se reemplazan para proyectar.
TEXTOS = {
    "definitiva": ("Configuración definitiva", "Configuración elegida por criterio de negocio"),
    "sku":        ("Si fuera por SKU", "¿Qué pasaría si se modelara por SKU en lugar de por marca?"),
    "corte2018":  ("Si se cortara en 2018", "¿Qué pasaría si se usara solo la historia desde 2018?"),
    "pesos":      ("Si fuera en pesos", "¿Qué pasaría si se modelara el valor en lugar de las unidades?"),
    "original":   ("Planteamiento original", "¿Qué habría concluido el trabajo con el planteamiento inicial?"),
}


def familia(modelo):
    from linea_base import familia as _fam
    return _fam(modelo)


def color_celda(v, vmin, vmax):
    """Escala verde-amarillo-rojo para la matriz."""
    t = 0 if vmax == vmin else (v - vmin) / (vmax - vmin)
    t = max(0, min(1, t))
    if t < .5:
        r, g, b = int(34 + (234 - 34) * t * 2), int(197 - (197 - 179) * t * 2), int(94 - 94 * t * 2)
    else:
        u = (t - .5) * 2
        r, g, b = int(234 + (220 - 234) * u), int(179 - (179 - 38) * u), int(0 + 38 * u)
    return f"rgba({r},{g},{b},.22)"


# ---------------------------------------------------------------- calculo

def cargar():
    f = DIR_SALIDAS / "experimento_sensibilidad.csv"
    if not f.exists():
        raise FileNotFoundError("No se encontro el resultado. Ejecuta primero: "
                                "python experimento_sensibilidad.py")
    r = pd.read_csv(f)
    v = DIR_SALIDAS / "experimento_sensibilidad_ventanas.csv"
    vent = pd.read_csv(v) if v.exists() else None
    return r, vent


def veredicto(ml, lb):
    if lb - ml >= UMBRAL_EMPATE:
        return "Machine Learning"
    if ml - lb >= UMBRAL_EMPATE:
        return "Línea base"
    return "Empate"


TEXTO_VEREDICTO = {"Machine Learning": "gana el Machine Learning",
                   "Línea base": "gana la línea base", "Empate": "empate técnico"}


def resumir(r):
    orden = list(dict.fromkeys(r["clave"]))
    filas = []
    for c in orden:
        d = r[r.clave == c].sort_values("MAPE")
        g = d.iloc[0]
        ml = d[~d.Modelo.map(es_linea_base)].iloc[0]     # el mejor de los tres modelos de ML
        # La conclusion se establece contra la linea base MAS FUERTE de la configuracion
        lb = d[d.Modelo.map(es_linea_base)].iloc[0]
        # La linea base mas estable puede ser distinta de la mas precisa
        lb_c = d[d.Modelo.map(es_linea_base)].sort_values("peor_ventana").iloc[0]
        etq, preg = TEXTOS.get(c, (g.Configuracion, g.pregunta))
        filas.append({
            "clave": c, "etiqueta": etq, "pregunta": preg,
            "factor": g.factor, "nivel": g.nivel, "ventana": g.ventana,
            "variable": g.variable, "series": int(g.series), "meses": int(g.meses),
            "ganador": f"{g.Modelo} · {g.Estrategia.lower()}", "familia": familia(g.Modelo),
            "mape_ganador": g.MAPE,
            "ml": ml.MAPE, "ml_det": f"{ml.Modelo} · {ml.Estrategia.lower()}", "ml_peor": ml.peor_ventana,
            "lb": lb.MAPE, "lb_det": f"{lb.Modelo} · {lb.Estrategia.lower()}",
            "lb_peor": lb_c.peor_ventana, "lb_cons_det": f"{lb_c.Modelo} · {lb_c.Estrategia.lower()}",
            "brecha": lb.MAPE - ml.MAPE, "veredicto": veredicto(ml.MAPE, lb.MAPE),
        })
    s = pd.DataFrame(filas)
    base = s[s.clave == "definitiva"].iloc[0]
    s["cambia"] = s["veredicto"] != base["veredicto"]
    return s, base


# ---------------------------------------------------------------- graficos

def grafico_brecha(s):
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    y = np.arange(len(s))[::-1]
    for yi, (_, f) in zip(y, s.iterrows()):
        ax.plot([f.ml, f.lb], [yi, yi], color="#cbd5e1", lw=3, zorder=1)
        ax.scatter(f.lb, yi, s=120, color=AZUL, zorder=3, label="Mejor línea base" if yi == y[0] else None)
        ax.scatter(f.ml, yi, s=120, color=NARANJA, zorder=3, label="Mejor Machine Learning" if yi == y[0] else None)
        ax.text(max(f.ml, f.lb) + .35, yi, f"{num(abs(f.brecha),1)} pts",
                va="center", fontsize=9, color="#475569")
    ax.set_yticks(y)
    ax.set_yticklabels(s["etiqueta"], fontsize=10)
    ax.set_xlabel("MAPE (%) — más a la izquierda es mejor")
    ax.grid(alpha=.15, axis="x")
    ax.set_xlim(0, s[["ml", "lb"]].max().max() * 1.22)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    return png(fig, "brecha")


def grafico_consistencia(s):
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    x = np.arange(len(s)); w = .36
    b1 = ax.bar(x - w / 2, s["lb_peor"], w, color=AZUL, label="Línea base más estable")
    b2 = ax.bar(x + w / 2, s["ml_peor"], w, color=NARANJA, label="Mejor Machine Learning")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .4,
                num(b.get_height(), 1), ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([e.replace("Si ", "Si\n").replace("Configuracion ", "Configuración\n")
                        .replace("Planteamiento ", "Planteamiento\n") for e in s["etiqueta"]], fontsize=9)
    ax.set_ylabel("Peor ventana (MAPE %)")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.15, axis="y")
    return png(fig, "consistencia")


# ---------------------------------------------------------------- html

CSS = """
:root{--bg:#fff;--fg:#0f172a;--muted:#64748b;--line:#e2e8f0;--card:#f8fafc;--accent:#1d4ed8;
--ok:#15803d;--okbg:#f0fdf4;--warn:#b45309;--warnbg:#fffbeb;--ml:#ea580c;--lb:#2563eb}
@media(prefers-color-scheme:dark){:root{--bg:#0b1120;--fg:#e2e8f0;--muted:#94a3b8;--line:#1e293b;
--card:#111827;--accent:#60a5fa;--ok:#4ade80;--okbg:#052e16;--warn:#fbbf24;--warnbg:#1c1917}}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);line-height:1.6;font-size:17px;
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:2.4rem 1.4rem 4rem}
header{border-bottom:3px solid var(--accent);padding-bottom:1rem;margin-bottom:1.8rem}
.eyebrow{color:var(--accent);font-size:.78rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;margin:0 0 .4rem}
h1{font-size:1.85rem;margin:0 0 .4rem;line-height:1.2}
.sub{color:var(--muted);font-size:.92rem;margin:0}
h2{font-size:1.3rem;margin:3rem 0 .4rem}
.intro{color:var(--muted);margin:0 0 1.2rem;font-size:.98rem}
.hero{display:grid;grid-template-columns:auto 1fr;gap:1.6rem;align-items:center;
background:var(--card);border:1px solid var(--line);border-radius:14px;padding:1.5rem 1.7rem}
.hero .big{font-size:4.2rem;font-weight:800;line-height:1;color:var(--accent)}
.hero .big small{font-size:1.6rem;color:var(--muted);font-weight:600}
.hero p{margin:0;font-size:1.08rem}
.hero p strong{color:var(--fg)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem}
.card{border:1px solid var(--line);border-radius:12px;padding:1.1rem 1.2rem;background:var(--bg);
display:flex;flex-direction:column;gap:.55rem}
.card.def{border:2px solid var(--accent);background:var(--card)}
.card .q{font-weight:700;font-size:1.02rem;line-height:1.35}
.card .tags{display:flex;gap:.35rem;flex-wrap:wrap}
.tag{font-size:.72rem;font-weight:600;padding:.15rem .5rem;border-radius:5px;background:var(--line);color:var(--muted)}
.tag.cambia{background:var(--accent);color:#fff}
.duelo{display:grid;grid-template-columns:1fr 1fr;gap:.5rem;margin:.2rem 0}
.duelo div{border-radius:8px;padding:.5rem .65rem;background:var(--card)}
.duelo .et{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;font-weight:700}
.duelo .v{font-size:1.45rem;font-weight:800;line-height:1.15}
.duelo .d{font-size:.75rem;color:var(--muted)}
.duelo .lb .v{color:var(--lb)} .duelo .ml .v{color:var(--ml)}
.duelo .gana{outline:2px solid currentColor}
.duelo .lb.gana{outline-color:var(--lb)} .duelo .ml.gana{outline-color:var(--ml)}
.veredicto{font-size:.88rem;font-weight:700;border-radius:7px;padding:.45rem .65rem}
.veredicto.igual{background:var(--okbg);color:var(--ok)}
.veredicto.distinto{background:var(--warnbg);color:var(--warn)}
.meta{font-size:.78rem;color:var(--muted)}
figure{margin:1.1rem 0}
figure img{max-width:100%;height:auto;display:block}
figcaption{color:var(--muted);font-size:.82rem;margin-top:.4rem}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.92rem;min-width:1180px}
th,td{padding:.6rem .7rem;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{font-size:.78rem;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
tr.def td{font-weight:700}
tr.def td:first-child{border-left:3px solid var(--accent)}
td.win{font-weight:800;text-decoration:underline;text-underline-offset:3px}
.respuesta{border-left:4px solid var(--accent);background:var(--card);border-radius:0 10px 10px 0;
padding:1.1rem 1.3rem;margin:1rem 0}
.respuesta p{margin:0 0 .7rem}.respuesta p:last-child{margin:0}
.respuesta .cita{font-style:italic;font-size:1.05rem}
footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line);color:var(--muted);font-size:.8rem}
@media print{.card{break-inside:avoid}}
"""


def construir(r, s, base, G):
    n = len(s)
    sostienen = int((~s["cambia"]).sum())
    variantes = s[s.clave != "definitiva"]
    cambian = variantes[variantes["cambia"]]
    gana = int((s.veredicto == "Machine Learning").sum())
    empata = int((s.veredicto == "Empate").sum())
    pierde = int((s.veredicto == "Línea base").sum())

    # Tarjetas
    tarjetas = []
    for _, f in s.iterrows():
        es_def = f.clave == "definitiva"
        ml_gana = f.veredicto == "Machine Learning"
        lb_gana = f.veredicto == "Línea base"
        delta = f.ml - base.ml
        tv = TEXTO_VEREDICTO[f.veredicto]
        if es_def:
            ver = f'<div class="veredicto igual">{tv[0].upper() + tv[1:]} · referencia de comparación</div>'
        elif f.cambia:
            # Ambar solo si la linea base gana: es el unico cambio que contradice la conclusion
            estilo = "distinto" if f.veredicto == "Línea base" else "igual"
            ver = f'<div class="veredicto {estilo}">A diferencia de la definitiva: {tv}</div>'
        else:
            ver = f'<div class="veredicto igual">Igual que la definitiva: {tv}</div>'

        tags = "".join(
            f'<span class="tag{" cambia" if (not es_def and f[k] != base[k]) else ""}">{f[k]}</span>'
            for k in ("nivel", "ventana", "variable"))
        meta = (f'{f.series} series · {f.meses} meses desde {r[r.clave == f.clave].desde.iloc[0]}'
                + ("" if es_def else f' · Machine Learning {("+" if delta > 0 else "−")}{num(abs(delta),2)} pts frente a la definitiva'))

        tarjetas.append(f'''<div class="card{" def" if es_def else ""}">
<div class="q">{f.pregunta}</div>
<div class="tags">{tags}</div>
<div class="duelo">
  <div class="lb{" gana" if lb_gana else ""}"><div class="et">Mejor línea base</div>
  <div class="v">{num(f.lb)}%</div><div class="d">{f.lb_det}</div></div>
  <div class="ml{" gana" if ml_gana else ""}"><div class="et">Mejor Machine Learning</div>
  <div class="v">{num(f.ml)}%</div><div class="d">{f.ml_det}</div></div>
</div>
{ver}
<div class="meta">{meta}</div>
</div>''')

    # Matriz transpuesta: un modelo y estrategia por fila, una configuracion por
    # columna. Con quince combinaciones, es la unica forma legible.
    vals = r["MAPE"]; vmin, vmax = vals.min(), vals.max()
    mejores = {c: r[r.clave == c]["MAPE"].min() for c in s.clave}
    filas_m = []
    for est, mod in COLUMNAS:
        celdas = []
        for c in s.clave:
            x = r[(r.clave == c) & (r.Estrategia == est) & (r.Modelo == mod)]
            if len(x):
                v = x["MAPE"].iloc[0]
                celdas.append(f'<td class="{"win" if v == mejores[c] else ""}" '
                              f'style="background:{color_celda(v, vmin, vmax)}">{num(v)}</td>')
            else:
                celdas.append("<td>–</td>")
        filas_m.append(f'<tr><td>{mod}</td><td>{NOMBRE_ESTRATEGIA.get(est, est)}</td>{"".join(celdas)}</tr>')
    CORTO = {"definitiva": "Elegida", "sku": "Por SKU", "corte2018": "Desde 2018",
             "pesos": "En pesos", "original": "Original"}
    cab = "<th>Modelo</th><th>Estrategia</th>" + "".join(f'<th>{CORTO.get(c, c)}</th>' for c in s.clave)

    # Texto de la respuesta corta
    resumen = (f"El Machine Learning supera a la mejor línea base en <strong>{gana} de {n}</strong> configuraciones"
               + (f" y empata en <strong>{empata}</strong>" if empata else "")
               + (f". La línea base gana en {pierde}." if pierde else ". En ninguna pierde.")
               + " En cada configuración se compara contra la más fuerte de las tres líneas base.")

    peor_ml = s["ml_peor"].max(); peor_lb = s["lb_peor"].max()
    # Posicion de la configuracion definitiva segun el error del mejor modelo:
    # si es la mas exigente, descarta la sospecha de haberla elegido por resultado
    rank_def = int(s["ml"].rank(method="min", ascending=False)
                   [s.clave == "definitiva"].iloc[0])
    def_mas_exigente = rank_def == 1
    texto_exigencia = (
        f"De hecho, la configuración definitiva es la que da al Machine Learning el error más alto de las {n}: "
        f"{num(base.ml)}% frente a un rango de {num(s['ml'].min())}% a {num(s['ml'].max())}%. Si la "
        f"elección se hubiera hecho para favorecer al Machine Learning, se habría escogido otra."
        if def_mas_exigente else
        f"La configuración definitiva ocupa el lugar {rank_def} de {n} por error del Machine Learning, "
        f"es decir que no es la que más lo favorece.")
    ml_mas_consistente = int((s["ml_peor"] < s["lb_peor"]).sum())

    return f"""<!DOCTYPE html>
<html lang="es"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Análisis de sensibilidad — Trabajo Integrador</title>
<style>{CSS}</style>
</head><body><div class="wrap">

<header>
<p class="eyebrow">Universidad del Valle · Maestría en Analítica e Inteligencia de Negocios</p>
<h1>¿Y si hubiéramos hecho otra cosa?</h1>
<p class="sub">Análisis de sensibilidad de las decisiones de diseño · Alejandro Arroyave Velásquez</p>
</header>

<div class="hero">
  <div class="big">{gana}<small>/{n}</small></div>
  <p>{resumen}</p>
</div>

<h2>Una pregunta por decisión</h2>
<p class="intro">Cada tarjeta parte de la configuración definitiva y cambia un solo factor. Las
etiquetas resaltadas indican qué se cambió. El recuadro marca el modelo que gana en esa
configuración.</p>
<div class="cards">
{"".join(tarjetas)}
</div>

<h2>La ventaja, configuración por configuración</h2>
<p class="intro">Distancia entre el mejor modelo de cada familia. Cuando el punto naranja está a la
izquierda del azul, el Machine Learning gana.</p>
<figure><img src="data:image/png;base64,{G['brecha']}" alt="Brecha entre familias de modelos">
<figcaption>MAPE del mejor modelo de cada familia en cada configuración.</figcaption></figure>

<h2>Consistencia: el error en la peor ventana</h2>
<p class="intro">Para planear inventario importa más evitar el error grande ocasional que ganar
unas décimas en promedio. Esta gráfica muestra el peor de los seis periodos evaluados, frente a la
línea base más estable de cada configuración, que no siempre es la más precisa.</p>
<figure><img src="data:image/png;base64,{G['consistencia']}" alt="Peor ventana por configuración">
<figcaption>El modelo de Machine Learning tiene una peor ventana más baja en {ml_mas_consistente} de las
{n} configuraciones.</figcaption></figure>

<h2>Matriz completa</h2>
<p class="intro">MAPE de cada estrategia y modelo. El color va de verde, menor error, a rojo. El
valor subrayado es el ganador de cada configuración.</p>
<div class="scroll"><table>
<tr>{cab}</tr>
{"".join(filas_m)}
</table></div>

<h2>Cómo responder la pregunta</h2>
<div class="respuesta">
<p class="cita">"¿Por qué eligieron esta configuración y no otra?"</p>
<p>La configuración se fijó <strong>antes</strong> de ver estos resultados y por razones independientes
de ellos. El nivel de marca, porque las estrategias comerciales, el presupuesto y la planeación se
definen por marca, y porque es el único nivel en que el panel y el ERP se cruzan. Las unidades,
porque el trabajo proyecta demanda y el valor incorpora la inflación. La historia completa, porque
el catálogo maestro une la codificación anterior y posterior a 2018.</p>
<p>{texto_exigencia}</p>
<p>Este análisis no justifica la elección: mide qué tan sensible es la conclusión a ella. Elegir la
configuración que mejor resultado diera sería ajustar el diseño a los datos de evaluación.</p>
</div>

<div class="respuesta">
<p class="cita">"¿Entonces el resultado depende de cómo se plantee el problema?"</p>
<p>La magnitud de la ventaja sí depende del diseño, y eso es un hallazgo del trabajo, no una
debilidad. {"En ninguna configuración la línea base supera con claridad al Machine Learning." if pierde == 0 else f"La línea base gana en {pierde} de {n} configuraciones, y el análisis permite explicar por qué."}{f" Donde hay empate, la diferencia es menor que la variación del propio XGBoost entre ejecuciones." if empata else ""}</p>
</div>

<div class="respuesta">
<p class="cita">"¿El resultado no cambió varias veces durante el trabajo?"</p>
<p>Sí, y por una razón identificada: las primeras comparaciones usaban tres ventanas de evaluación,
18 meses. Con esa longitud el resultado dependía del periodo particular evaluado y se invertía
según la configuración. Con seis ventanas, 36 meses que cubren distintos regímenes del mercado, la
dirección de la conclusión se estabiliza. Es la razón por la que el protocolo se amplió, y está
documentada en la bitácora de decisiones.</p>
<p>También cambió al incorporar Prophet como segunda línea base, que resultó más fuerte que
Holt-Winters en varias configuraciones. Por eso el trabajo compara siempre contra la más fuerte de
las dos: compararse con la más débil inflaría la ventaja del Machine Learning.</p>
</div>

<footer>
Protocolo común a todas las configuraciones: origen móvil, seis ventanas de seis meses (36 meses de
evaluación fuera de muestra), predicción recursiva y error medido sobre el total del segmento.
Generado por <code>generar_informe_sensibilidad.py</code> a partir de <code>experimento_sensibilidad.py</code>.
</footer>

</div></body></html>"""


def main():
    r, _ = cargar()
    s, base = resumir(r)
    G = {"brecha": grafico_brecha(s), "consistencia": grafico_consistencia(s)}
    html = construir(r, s, base, G)
    DIR_SALIDAS.mkdir(exist_ok=True)
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Listo: {SALIDA} ({len(html)//1024} KB)")
    print("\nResumen:")
    for _, f in s.iterrows():
        print(f"  {f.etiqueta:26s} {f.veredicto:16s} | ML {f.ml:5.2f}% vs {f.lb_det} {f.lb:5.2f}%"
              f"{'  <- cambia' if f.cambia else ''}")


if __name__ == "__main__":
    main()
