"""
Diagnostico de Prophet
Trabajo Integrador | Universidad del Valle

Cuando Prophet falla con "'Prophet' object has no attribute 'stan_backend'",
la causa real queda oculta en su registro interno. Este script la muestra,
junto con las versiones instaladas y la ubicacion del motor de calculo.

Uso, desde la carpeta del proyecto:
    .venv\\Scripts\\python.exe diagnostico_prophet.py
"""

import importlib.metadata as md
import logging
import platform
import sys
from pathlib import Path

print("=" * 70)
print("DIAGNOSTICO DE PROPHET")
print("=" * 70)
print(f"Python      : {sys.version.split()[0]}  ({sys.executable})")
print(f"Sistema     : {platform.platform()}")
print(f"Carpeta     : {Path.cwd()}")
if " " in str(Path.cwd()):
    print("  Aviso: la ruta tiene espacios. En Windows, el motor de Prophet a veces")
    print("  falla con rutas que tienen espacios o puntos.")
for p in ["prophet", "cmdstanpy", "pandas", "numpy", "holidays"]:
    try:
        print(f"{p:12s}: {md.version(p)}")
    except Exception:
        print(f"{p:12s}: NO INSTALADO")

# Registro detallado: aqui aparece la causa real
mensajes = []
class Captura(logging.Handler):
    def emit(self, r):
        mensajes.append(f"[{r.name} {r.levelname}] {r.getMessage()}")
for nombre in ("prophet", "cmdstanpy"):
    lg = logging.getLogger(nombre)
    lg.setLevel(logging.DEBUG)
    lg.addHandler(Captura())

print("\nModelo compilado de Prophet:")
try:
    import prophet
    carpeta = Path(prophet.__file__).parent / "stan_model"
    print(f"  carpeta: {carpeta}")
    for f in sorted(carpeta.glob("*"))[:10]:
        print(f"  - {f.name}")
except Exception as e:
    print(f"  No se pudo importar prophet: {type(e).__name__}: {e}")

print("\nPrueba de carga del motor:")
try:
    from prophet import Prophet
    m = Prophet()
    print(f"  Motor cargado: {type(m.stan_backend).__name__}")
    import pandas as pd
    df = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=36, freq="MS"),
                       "y": [100 + i + (i % 12) * 3 for i in range(36)]})
    m.fit(df)
    print("  Ajuste de prueba: OK. Prophet funciona en este entorno.")
except Exception as e:
    print(f"  FALLA: {type(e).__name__}: {e}")

print("\nRegistro interno de Prophet (la causa real suele estar aqui):")
for m_ in mensajes[-15:] or ["  (sin mensajes)"]:
    print("  " + m_)
print("=" * 70)
