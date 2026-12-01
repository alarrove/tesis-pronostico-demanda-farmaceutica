"""
Panel de control local del pipeline del Trabajo Integrador
Universidad del Valle | Maestria en Analitica e Inteligencia de Negocios

Interfaz web local para 1) ejecutar cada modulo del pipeline sin usar la
terminal, 2) ejecutar la cadena completa respetando el orden de dependencias, y
3) abrir las salidas generadas desde el mismo panel.

Servidor HTTP con libreria estandar unicamente (http.server). No agrega ninguna
dependencia al proyecto. Se ata SOLO a 127.0.0.1: es una herramienta local de un
solo usuario, no se expone en red.

Cada modulo se lanza con subprocess, igual que si se corriera a mano en la
terminal. Eso aisla memoria y errores entre corridas, y permite que un modulo
lento no bloquee al panel.

Uso:
    python panel_control.py [--puerto 8770] [--sin-navegador]
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from rutas import DIR_ENTRADAS, INSUMOS, RAIZ, ubicacion

SALIDAS = RAIZ / "salidas"
LOGS = SALIDAS / "logs"

# Carga de archivos desde el panel
MAX_SUBIDA = 500 * 1024 * 1024      # 500 MB
FIRMAS = {".parquet": b"PAR1", ".xlsx": b"PK"}   # bytes iniciales de cada formato
DIR_ANTERIORES = DIR_ENTRADAS / "anteriores"     # respaldo al reemplazar un insumo

# Identidad institucional. El logo es opcional: si existe un archivo con alguno
# de estos nombres en la carpeta del proyecto, se muestra en el encabezado.
# Descargalo del sitio oficial de la universidad; no se incluye con el codigo.
LOGOS_POSIBLES = ["logo_univalle.png", "logo_univalle.jpg", "logo_univalle.svg", "logo.png"]

IDENTIDAD = {
    "universidad": "Universidad del Valle",
    "facultad": "Facultad de Ingenieria",
    "escuela": "Escuela de Ingenieria de Sistemas y Computacion",
    "programa": "Maestria en Analitica e Inteligencia de Negocios",
    "proyecto": "Modelo predictivo de demanda con datos Nielsen y ERP",
    "autor": "Alejandro Arroyave Velasquez",
    "director": "Orlando Joaqui Barandica",
}


def _ruta_logo():
    for nombre in LOGOS_POSIBLES:
        f = RAIZ / nombre
        if f.is_file():
            return f
    return None

# Archivos de datos que el pipeline necesita
# INSUMOS se define en rutas.py, que es la fuente unica de los archivos de entrada.

# id -> configuracion del modulo. 'orden' define la cadena completa.
MODULOS = {
    "nielsen": {
        "nombre": "Verificacion del sell-out (Nielsen)",
        "script": "pipeline_nielsen.py",
        "detalle": "Unifica los archivos del panel, aplica filtros y cruza la maestra.",
        "orden": 1, "salidas": [],
    },
    "deltain": {
        "nombre": "Verificacion del sell-in (DeltaIn)",
        "script": "pipeline_deltain.py",
        "detalle": "Convierte la colocacion a serie mensual y homologa el subcanal.",
        "orden": 2, "salidas": [],
    },
    "gap": {
        "nombre": "Analisis del desacoplamiento (OE3)",
        "script": "analisis_gap.py",
        "detalle": "Brecha entre colocacion y evacuacion por marca.",
        "orden": 3, "salidas": ["analisis_gap.xlsx"],
    },
    "eda": {
        "nombre": "Analisis exploratorio extendido",
        "script": "ejecutar_eda_extendido.py",
        "detalle": "Valor frente a volumen, estructura temporal, panel y estacionalidad.",
        "orden": 4, "salidas": ["eda_extendido.xlsx"],
    },
    "ciclo": {
        "nombre": "Informe del ciclo de datos",
        "script": "generar_informe_ciclo.py",
        "detalle": "Documento HTML: construccion, calidad y exploracion de la serie.",
        "orden": 5, "salidas": ["informe_ciclo_completo.html"],
    },
    "modelo": {
        "nombre": "Modelo definitivo: SKU frente a marca (OE4 y OE5)",
        "script": "modelo_definitivo.py",
        "detalle": "Seis ventanas de seis meses, tres lineas base y tres modelos de ML; la red con diez semillas. Tarda cerca de una hora.",
        "orden": 6, "salidas": ["modelo_resumen.csv", "modelo_predicciones.csv"],
    },
    "informe_modelo": {
        "nombre": "Informe de resultados del modelo",
        "script": "generar_informe_modelo.py",
        "detalle": "Documento HTML con la comparacion, las graficas y las conclusiones.",
        "orden": 7, "salidas": ["informe_modelo.html"],
    },
    "sensibilidad": {
        "nombre": "Analisis de sensibilidad (opcional)",
        "script": "experimento_sensibilidad.py",
        "detalle": "Responde 'y si hubieran hecho otra cosa?' y deja el informe HTML listo. Puede tardar dos horas y media o mas.",
        "orden": 8, "salidas": ["informe_sensibilidad.html", "experimento_sensibilidad.csv",
                                 "experimento_sensibilidad_ventanas.csv"], "opcional": True,
    },
    "informe_sensibilidad": {
        "nombre": "Regenerar solo el informe de sensibilidad (opcional)",
        "script": "generar_informe_sensibilidad.py",
        "detalle": "Reconstruye el HTML con los resultados ya calculados, sin repetir el calculo. Tarda segundos.",
        "orden": 9, "salidas": ["informe_sensibilidad.html"], "opcional": True,
    },
    "robustez": {
        "nombre": "Robustez frente a la semilla (opcional)",
        "script": "robustez_semillas.py",
        "detalle": "Mide cuanto cambia el error de XGBoost y Random Forest con cinco semillas. Tarda unos 15 minutos.",
        "orden": 10, "salidas": ["robustez_semillas.csv"], "opcional": True,
    },
}

# La cadena completa excluye los modulos opcionales
CADENA = [k for k, v in sorted(MODULOS.items(), key=lambda x: x[1]["orden"])
          if not v.get("opcional")]
TODOS = [k for k, _ in sorted(MODULOS.items(), key=lambda x: x[1]["orden"])]

_estado = {k: {"estado": "pendiente", "inicio": None, "fin": None,
               "codigo": None, "mensaje": ""} for k in MODULOS}
_cadena = {"activa": False, "actual": None, "cancelar": False}
_lock = threading.RLock()   # reentrante: _snapshot consulta el estado dentro del lock


# ---------------------------------------------------------------- ejecucion

def _fijar(mid, **kw):
    with _lock:
        _estado[mid].update(kw)


def _ejecutar(mid) -> int:
    cfg = MODULOS[mid]
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{mid}.log"

    _fijar(mid, estado="corriendo", inicio=datetime.now().isoformat(timespec="seconds"),
           fin=None, codigo=None, mensaje="")

    with open(log, "w", encoding="utf-8") as f:
        f.write(f"=== {cfg['nombre']} ===\n")
        f.write(f"Inicio: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"Comando: {sys.executable} {cfg['script']}\n\n")
        f.flush()
        try:
            # Salida en UTF-8: en Windows la salida redirigida usa cp1252, que no
            # tiene caracteres como la flecha de las etiquetas de periodo.
            # Solo se cambia la codificacion de la salida. No se activa el modo
            # UTF-8 global de Python (PYTHONUTF8), porque altera como se leen las
            # salidas de otros programas e impide que Prophet cargue su motor en Windows.
            entorno = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
            entorno["PYTHONIOENCODING"] = "utf-8"
            p = subprocess.run([sys.executable, cfg["script"]], cwd=str(RAIZ),
                               stdout=f, stderr=subprocess.STDOUT, text=True, env=entorno)
            codigo = p.returncode
        except Exception as e:
            f.write(f"\nERROR al lanzar el proceso: {type(e).__name__}: {e}\n")
            codigo = -1
        f.write(f"\nFin: {datetime.now():%Y-%m-%d %H:%M:%S} | codigo {codigo}\n")

    _fijar(mid, estado="ok" if codigo == 0 else "error",
           fin=datetime.now().isoformat(timespec="seconds"), codigo=codigo,
           mensaje="" if codigo == 0 else "Revisa el log")
    return codigo


def _hilo_modulo(mid):
    def run():
        _ejecutar(mid)
    threading.Thread(target=run, daemon=True).start()


def _hilo_cadena():
    def run():
        with _lock:
            _cadena.update(activa=True, cancelar=False, actual=None)
        for mid in CADENA:
            with _lock:
                if _cadena["cancelar"]:
                    break
                _cadena["actual"] = mid
            if _ejecutar(mid) != 0:
                _fijar(mid, mensaje="La cadena se detuvo aqui")
                break
        with _lock:
            _cadena.update(activa=False, actual=None)
    threading.Thread(target=run, daemon=True).start()


def _ocupado() -> bool:
    with _lock:
        return _cadena["activa"] or any(v["estado"] == "corriendo" for v in _estado.values())


# ---------------------------------------------------------------- estado

def _snapshot():
    SALIDAS.mkdir(exist_ok=True)
    with _lock:
        mods = []
        for mid in TODOS:
            cfg = MODULOS[mid]
            e = dict(_estado[mid])
            archivos = []
            for nombre in cfg["salidas"]:
                f = SALIDAS / nombre
                if f.exists():
                    archivos.append({
                        "nombre": nombre,
                        "tam_kb": round(f.stat().st_size / 1024),
                        "fecha": datetime.fromtimestamp(f.stat().st_mtime)
                                         .strftime("%Y-%m-%d %H:%M"),
                    })
            log = LOGS / f"{mid}.log"
            dur = None
            if e["inicio"]:
                fin = (datetime.fromisoformat(e["fin"]) if e["fin"]
                       else datetime.now())
                dur = int((fin - datetime.fromisoformat(e["inicio"])).total_seconds())
            mods.append({"id": mid, "nombre": cfg["nombre"], "detalle": cfg["detalle"],
                         "script": cfg["script"], "orden": cfg["orden"],
                         "archivos": archivos, "tiene_log": log.exists(),
                         "duracion_s": dur, **e})
        insumos = []
        for n, d in INSUMOS:
            ub = ubicacion(n)
            f = (DIR_ENTRADAS / n) if ub == "entradas" else (RAIZ / n)
            insumos.append({
                "nombre": n, "detalle": d, "existe": ub is not None, "ubicacion": ub,
                "tam_kb": round(f.stat().st_size / 1024) if ub else None,
                "fecha": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if ub else None,
            })
        hechos = sum(1 for m in mods if m["estado"] == "ok" and m["id"] in CADENA)
        return {"modulos": mods, "insumos": insumos,
                "cadena": dict(_cadena), "ocupado": _ocupado(),
                "progreso": {"hechos": hechos, "total": len(CADENA)},
                "identidad": IDENTIDAD, "tiene_logo": _ruta_logo() is not None}


# ---------------------------------------------------------------- html

PAGINA = """<!DOCTYPE html>
<html lang="es"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Panel de control — Trabajo Integrador</title>
<style>
:root{--bg:#fff;--fg:#0f172a;--muted:#64748b;--line:#e2e8f0;--card:#f8fafc;--accent:#1d4ed8;
--ok:#15803d;--okbg:#f0fdf4;--run:#b45309;--runbg:#fffbeb;--err:#b91c1c;--errbg:#fef2f2}
@media(prefers-color-scheme:dark){:root{--bg:#0b1120;--fg:#e2e8f0;--muted:#94a3b8;--line:#1e293b;
--card:#111827;--accent:#60a5fa;--ok:#4ade80;--okbg:#052e16;--run:#fbbf24;--runbg:#1c1917;
--err:#f87171;--errbg:#1f1315}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-size:15px;line-height:1.55;
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:2rem 1.1rem 4rem}
header{border-bottom:3px solid var(--accent);padding-bottom:.9rem;margin-bottom:1.1rem}
.marca{display:flex;align-items:center;gap:.85rem;margin-bottom:.8rem}
.marca img{height:54px;width:auto;flex:none}
.marca-txt .u{font-weight:700;font-size:.95rem;letter-spacing:.01em}
.marca-txt .p{color:var(--muted);font-size:.82rem}
h1{font-size:1.4rem;margin:0 0 .25rem}
.sub{color:var(--muted);font-size:.85rem;margin:0}
.progreso{display:flex;align-items:center;gap:.7rem;margin:0 0 .4rem}
.barra-fondo{flex:1;height:7px;background:var(--line);border-radius:4px;overflow:hidden}
.barra-llena{height:100%;background:var(--accent);width:0;transition:width .35s}
.pct{font-size:.78rem;color:var(--muted);min-width:5.5rem;text-align:right}
.dur{font-size:.74rem;color:var(--muted);margin-left:.4rem}
h2{font-size:.95rem;margin:2rem 0 .7rem;color:var(--muted);text-transform:uppercase;
letter-spacing:.07em;font-weight:700}
.barra{display:flex;gap:.6rem;flex-wrap:wrap;margin:1.2rem 0}
button{font:inherit;font-weight:600;border:1px solid var(--line);background:var(--card);
color:var(--fg);padding:.5rem .95rem;border-radius:7px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--accent);color:var(--accent)}
button:disabled{opacity:.45;cursor:not-allowed}
button.primario{background:var(--accent);color:#fff;border-color:var(--accent)}
button.primario:hover:not(:disabled){opacity:.9;color:#fff}
.mod{border:1px solid var(--line);border-radius:9px;padding:.85rem 1rem;margin-bottom:.7rem;
background:var(--card)}
.mod.corriendo{border-color:var(--run);background:var(--runbg)}
.mod.ok{border-color:var(--ok)}
.mod.error{border-color:var(--err);background:var(--errbg)}
.fila{display:flex;align-items:flex-start;gap:.8rem;flex-wrap:wrap}
.num{font-size:.75rem;font-weight:700;color:var(--muted);min-width:1.3rem;padding-top:.2rem}
.info{flex:1;min-width:230px}
.nom{font-weight:600}
.det{font-size:.84rem;color:var(--muted)}
.acc{display:flex;gap:.4rem;align-items:center}
.tag{font-size:.7rem;font-weight:700;padding:.12rem .5rem;border-radius:5px;white-space:nowrap}
.t-pendiente{background:var(--line);color:var(--muted)}
.t-corriendo{background:var(--runbg);color:var(--run)}
.t-ok{background:var(--okbg);color:var(--ok)}
.t-error{background:var(--errbg);color:var(--err)}
.salidas{margin-top:.6rem;padding-top:.55rem;border-top:1px dashed var(--line);
display:flex;gap:.5rem;flex-wrap:wrap}
.salidas a{font-size:.83rem;color:var(--accent);text-decoration:none;border:1px solid var(--line);
padding:.2rem .55rem;border-radius:6px;background:var(--bg)}
.salidas a:hover{border-color:var(--accent)}
.salidas .meta{font-size:.74rem;color:var(--muted)}
.ins{display:flex;gap:.6rem;align-items:center;font-size:.86rem;padding:.3rem 0}
.punto{width:8px;height:8px;border-radius:50%;flex:none}
.si{background:var(--ok)}.no{background:var(--err)}
.ins .d{color:var(--muted);font-size:.8rem}
.ins{flex-wrap:wrap;border-bottom:1px solid var(--line);padding:.55rem 0}
.ins-txt{display:flex;flex-direction:column;flex:1;min-width:230px}
.ins .ub{font-size:.78rem;color:var(--muted);min-width:200px}
.ins .ub.raiz{color:var(--run)} .ins .ub.falta{color:var(--err);font-weight:700}
.ins button{padding:.3rem .7rem;font-size:.82rem}
.ayuda{font-size:.84rem;color:var(--muted);margin:0 0 .5rem}
pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.8rem;
font-size:.78rem;max-height:340px;overflow:auto;white-space:pre-wrap;margin:.6rem 0 0}
.oculto{display:none}
footer{margin-top:2.5rem;padding-top:.9rem;border-top:1px solid var(--line);
color:var(--muted);font-size:.78rem}
</style></head><body><div class="wrap">

<header>
<div class="marca">
  <img id="logo" class="oculto" src="/logo" alt="Escudo institucional">
  <div class="marca-txt">
    <div class="u" id="universidad"></div>
    <div class="p" id="programa"></div>
  </div>
</div>
<h1>Panel de control del pipeline</h1>
<p class="sub" id="proyecto"></p>
</header>

<div class="progreso">
  <div class="barra-fondo"><div class="barra-llena" id="barra"></div></div>
  <span class="pct" id="pct"></span>
</div>

<h2>Insumos</h2>
<p class="ayuda">Coloca los archivos en la carpeta <b>entradas</b> o cárgalos aquí. Cada uno se guarda
con el nombre que el proyecto espera, sin importar cómo se llame en tu equipo. Si reemplazas uno,
la versión anterior queda respaldada en <b>entradas/anteriores</b>.</p>
<div id="insumos"></div>
<div class="barra">
<button onclick="abrir('entradas')">Abrir carpeta de entradas</button>
<button onclick="abrir('salidas')">Abrir carpeta de salidas</button>
</div>

<div class="barra">
<button class="primario" id="btn-todo" onclick="ejecutarTodo()">Ejecutar todo en orden</button>
<button id="btn-cancelar" onclick="cancelar()">Detener la cadena</button>
<button onclick="refrescar()">Actualizar</button>
</div>

<h2>Modulos</h2>
<div id="modulos"></div>

<footer>
<div id="pie"></div>
<div id="creditos" style="margin-top:.5rem"></div>
</footer>

<script>
let estado = null;

async function refrescar(){
  const r = await fetch('/api/estado');
  estado = await r.json();
  pintar();
}

function fmtDur(s){
  if(s===null||s===undefined) return '';
  if(s<60) return s+' s';
  const m=Math.floor(s/60), r=s%60;
  return m+' min '+(r?r+' s':'');
}

function pintar(){
  const id = estado.identidad;
  document.getElementById('universidad').textContent = id.universidad;
  document.getElementById('programa').textContent = id.programa;
  document.getElementById('proyecto').textContent = id.proyecto;
  document.getElementById('creditos').innerHTML =
    `${id.facultad} · ${id.escuela}<br>${id.autor} · Director: ${id.director}`;
  if(estado.tiene_logo) document.getElementById('logo').classList.remove('oculto');

  const pr = estado.progreso;
  const pct = Math.round(pr.hechos / pr.total * 100);
  document.getElementById('barra').style.width = pct + '%';
  document.getElementById('pct').textContent = pr.hechos + ' de ' + pr.total + ' listos';

  document.getElementById('insumos').innerHTML = estado.insumos.map(i => {
    let ub, cls;
    if (cargas[i.nombre]) { ub = cargas[i.nombre]; cls = ''; }
    else if (i.ubicacion === 'entradas') { ub = `en entradas · ${i.tam_kb} KB · ${i.fecha}`; cls = ''; }
    else if (i.ubicacion === 'raiz') { ub = 'en la raíz: muévelo a entradas'; cls = 'raiz'; }
    else { ub = 'Falta'; cls = 'falta'; }
    return `<div class="ins"><span class="punto ${i.existe?'si':'no'}"></span>
      <div class="ins-txt"><span>${i.nombre}</span><span class="d">${i.detalle}</span></div>
      <span class="ub ${cls}">${ub}</span>
      <button onclick="cargar('${i.nombre}', ${i.existe})" ${estado.ocupado?'disabled':''}>${i.existe?'Reemplazar':'Cargar'}</button>
    </div>`;
  }).join('');

  const faltan = estado.insumos.some(i => !i.existe);
  document.getElementById('btn-todo').disabled = estado.ocupado || faltan;
  document.getElementById('btn-cancelar').disabled = !estado.cadena.activa;

  document.getElementById('modulos').innerHTML = estado.modulos.map(m => {
    const arch = m.archivos.map(a =>
      `<a href="/salidas/${a.nombre}" target="_blank">${a.nombre}</a>
       <span class="meta">${a.tam_kb} KB · ${a.fecha}</span>`).join('');
    return `<div class="mod ${m.estado}">
      <div class="fila">
        <div class="num">${m.orden}</div>
        <div class="info">
          <div class="nom">${m.nombre}</div>
          <div class="det">${m.detalle}</div>
          ${m.mensaje ? `<div class="det" style="color:var(--err)">${m.mensaje}</div>` : ''}
        </div>
        <div class="acc">
          <span class="tag t-${m.estado}">${m.estado}</span>
          ${m.duracion_s!==null?`<span class="dur">${fmtDur(m.duracion_s)}</span>`:''}
          <button onclick="correr('${m.id}')" ${estado.ocupado?'disabled':''}>Ejecutar</button>
          ${m.tiene_log?`<button onclick="verLog('${m.id}')">Log</button>`:''}
        </div>
      </div>
      ${arch ? `<div class="salidas">${arch}</div>` : ''}
      <pre id="log-${m.id}" class="oculto"></pre>
    </div>`;
  }).join('');

  const c = estado.cadena;
  const nombreActual = c.actual
    ? (estado.modulos.find(x => x.id === c.actual) || {}).nombre
    : null;
  document.getElementById('pie').textContent = c.activa
    ? 'Cadena en ejecución. Ejecutando: ' + (nombreActual || c.actual)
    : 'Las salidas quedan en la carpeta salidas/';
}

async function correr(id){
  await fetch('/api/ejecutar', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({modulo:id})});
  refrescar();
}
async function ejecutarTodo(){
  await fetch('/api/ejecutar', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({todo:true})});
  refrescar();
}
const cargas = {};

function cargar(nombre, existe){
  const inp = document.createElement('input');
  inp.type = 'file';
  inp.accept = nombre.endsWith('.parquet') ? '.parquet' : '.xlsx';
  inp.onchange = async () => {
    const f = inp.files[0];
    if (!f) return;
    if (existe && !confirm(`¿Reemplazar ${nombre} con "${f.name}"?\\nLa versión anterior queda en entradas/anteriores.`)) return;
    cargas[nombre] = `Cargando "${f.name}"...`;
    pintar();
    try {
      const r = await fetch('/api/subir?archivo=' + encodeURIComponent(nombre), {method:'POST', body:f});
      const j = await r.json();
      if (!j.ok) alert('No se pudo cargar ' + nombre + ':\\n' + j.error);
    } catch (e) { alert('Error al cargar ' + nombre + ': ' + e); }
    delete cargas[nombre];
    refrescar();
  };
  inp.click();
}

async function abrir(carpeta){
  const r = await fetch('/api/abrir', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({carpeta})});
  const j = await r.json();
  if (!j.ok) alert(j.error);
}

async function cancelar(){
  await fetch('/api/cancelar', {method:'POST'});
  refrescar();
}
async function verLog(id){
  const el = document.getElementById('log-'+id);
  if(!el.classList.contains('oculto')){ el.classList.add('oculto'); return; }
  const r = await fetch('/api/log/'+id);
  el.textContent = await r.text();
  el.classList.remove('oculto');
  el.scrollTop = el.scrollHeight;
}

refrescar();
setInterval(() => {
  if(!estado) return refrescar();
  if(estado.ocupado) refrescar();
}, 2500);
</script>
</div></body></html>
"""


# ---------------------------------------------------------------- servidor

class Handler(BaseHTTPRequestHandler):
    def _json(self, codigo, datos):
        cuerpo = json.dumps(datos).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def _texto(self, codigo, texto, tipo="text/plain; charset=utf-8"):
        cuerpo = texto.encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        ruta = unquote(urlsplit(self.path).path)

        if ruta in ("/", "/index.html"):
            return self._texto(200, PAGINA, "text/html; charset=utf-8")
        if ruta == "/api/estado":
            return self._json(200, _snapshot())
        if ruta.startswith("/api/log/"):
            mid = ruta.split("/api/log/", 1)[1]
            log = LOGS / f"{mid}.log"
            if mid not in MODULOS or not log.exists():
                return self._texto(404, "Sin log todavia.")
            return self._texto(200, log.read_text(encoding="utf-8", errors="replace"))
        if ruta == "/logo":
            f = _ruta_logo()
            if not f:
                return self._texto(404, "Sin logo")
            tipos = {".png": "image/png", ".jpg": "image/jpeg",
                     ".jpeg": "image/jpeg", ".svg": "image/svg+xml"}
            datos = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", tipos.get(f.suffix.lower(), "image/png"))
            self.send_header("Content-Length", str(len(datos)))
            self.end_headers()
            return self.wfile.write(datos)
        if ruta.startswith("/salidas/"):
            return self._servir(ruta.split("/salidas/", 1)[1])
        self._texto(404, "No encontrado")

    def _servir(self, nombre):
        # Solo archivos directamente dentro de salidas/: evita rutas relativas
        destino = (SALIDAS / nombre).resolve()
        if destino.parent != SALIDAS.resolve() or not destino.is_file():
            return self._texto(404, "Archivo no disponible")
        tipos = {".html": "text/html; charset=utf-8", ".csv": "text/csv; charset=utf-8",
                 ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                 ".json": "application/json", ".png": "image/png"}
        datos = destino.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", tipos.get(destino.suffix.lower(),
                                                   "application/octet-stream"))
        self.send_header("Content-Length", str(len(datos)))
        if destino.suffix.lower() in (".xlsx", ".csv"):
            self.send_header("Content-Disposition", f'attachment; filename="{destino.name}"')
        self.end_headers()
        self.wfile.write(datos)

    def _subir(self, query):
        """Recibe un archivo crudo y lo guarda en entradas/ con el nombre esperado."""
        nombre = parse_qs(query).get("archivo", [""])[0]
        if nombre not in {n for n, _ in INSUMOS}:
            return self._json(400, {"ok": False, "error": "Archivo no reconocido como insumo."})
        if _ocupado():
            return self._json(409, {"ok": False,
                                    "error": "Hay una ejecución en curso. Espera a que termine."})
        largo = int(self.headers.get("Content-Length") or 0)
        if largo <= 0:
            return self._json(400, {"ok": False, "error": "El archivo está vacío."})
        if largo > MAX_SUBIDA:
            return self._json(413, {"ok": False, "error": "El archivo supera 500 MB."})

        datos = self.rfile.read(largo)
        firma = FIRMAS.get(Path(nombre).suffix.lower())
        if firma and not datos.startswith(firma):
            return self._json(400, {"ok": False, "error":
                f"El contenido no corresponde a un archivo {Path(nombre).suffix}. "
                "Verifica que elegiste el archivo correcto."})

        DIR_ENTRADAS.mkdir(parents=True, exist_ok=True)
        destino = DIR_ENTRADAS / nombre
        if destino.exists():
            DIR_ANTERIORES.mkdir(parents=True, exist_ok=True)
            marca = datetime.now().strftime("%Y%m%d_%H%M%S")
            destino.replace(DIR_ANTERIORES / f"{destino.stem}_{marca}{destino.suffix}")
        temporal = DIR_ENTRADAS / (nombre + ".cargando")
        temporal.write_bytes(datos)
        temporal.replace(destino)          # reemplazo atomico: nunca queda un archivo a medias
        return self._json(200, {"ok": True, "archivo": nombre,
                                "tam_kb": round(len(datos) / 1024)})

    def _abrir_carpeta(self, carpeta):
        destinos = {"entradas": DIR_ENTRADAS, "salidas": SALIDAS}
        if carpeta not in destinos:
            return self._json(400, {"ok": False, "error": "Carpeta no reconocida."})
        d = destinos[carpeta]
        d.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(d))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(d)])
            else:
                subprocess.Popen(["xdg-open", str(d)])
            return self._json(200, {"ok": True})
        except Exception as e:
            return self._json(500, {"ok": False, "error": f"No se pudo abrir la carpeta: {e}"})

    def do_POST(self):
        partes = urlsplit(self.path)
        ruta = unquote(partes.path)
        # La carga de archivos llega en crudo: se atiende antes de leer el cuerpo como JSON
        if ruta == "/api/subir":
            return self._subir(partes.query)
        largo = int(self.headers.get("Content-Length") or 0)
        cuerpo = {}
        if largo:
            try:
                cuerpo = json.loads(self.rfile.read(largo).decode("utf-8"))
            except Exception:
                cuerpo = {}

        if ruta == "/api/abrir":
            return self._abrir_carpeta(cuerpo.get("carpeta", ""))

        if ruta == "/api/cancelar":
            with _lock:
                _cadena["cancelar"] = True
            return self._json(200, {"ok": True})

        if ruta == "/api/ejecutar":
            if _ocupado():
                return self._json(409, {"ok": False, "error": "Ya hay una ejecucion en curso"})
            if cuerpo.get("todo"):
                _hilo_cadena()
                return self._json(200, {"ok": True, "cadena": True})
            mid = cuerpo.get("modulo")
            if mid not in MODULOS:
                return self._json(400, {"ok": False, "error": "Modulo desconocido"})
            _hilo_modulo(mid)
            return self._json(200, {"ok": True, "modulo": mid})

        self._json(404, {"ok": False, "error": "No encontrado"})

    def log_message(self, formato, *args):
        pass    # el panel no ensucia la consola con cada peticion


def main():
    ap = argparse.ArgumentParser(description="Panel de control del pipeline")
    ap.add_argument("--puerto", type=int, default=8770)
    ap.add_argument("--sin-navegador", action="store_true")
    args = ap.parse_args()

    SALIDAS.mkdir(exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    DIR_ENTRADAS.mkdir(exist_ok=True)

    url = f"http://127.0.0.1:{args.puerto}/"
    servidor = ThreadingHTTPServer(("127.0.0.1", args.puerto), Handler)

    faltan = [n for n, _ in INSUMOS if ubicacion(n) is None]
    en_raiz = [n for n, _ in INSUMOS if ubicacion(n) == "raiz"]
    print(f"Panel disponible en {url}")
    print(f"Carpeta de entradas: {DIR_ENTRADAS}")
    if faltan:
        print("Faltan insumos:", ", ".join(faltan))
    if en_raiz:
        print("En la raiz (conviene moverlos a entradas):", ", ".join(en_raiz))
    print("Ctrl+C para detenerlo.\n")

    if not args.sin_navegador:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nPanel detenido.")
        servidor.shutdown()


if __name__ == "__main__":
    main()
