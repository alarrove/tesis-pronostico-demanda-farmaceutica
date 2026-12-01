"""
Rutas del proyecto
Trabajo Integrador | Universidad del Valle

Define en un solo lugar donde viven las entradas y las salidas, para que ningun
script dependa de la carpeta desde la que se ejecuta.

    entradas/   archivos de datos que se entregan al proyecto (no se versionan)
    salidas/    todo lo que el proyecto genera (no se versiona)

Las rutas se resuelven desde la ubicacion de este archivo, de modo que los
scripts funcionan igual desde el panel, desde la terminal o desde un IDE.
"""

import sys
from pathlib import Path

# En Windows la consola y la salida redirigida usan cp1252, que no tiene todos
# los caracteres que pueden aparecer en los datos o en los textos (por ejemplo,
# la flecha de las etiquetas de periodo). Se fuerza UTF-8 y, como respaldo, un
# caracter que no se pueda escribir se reemplaza en lugar de detener el script.
for _flujo in (sys.stdout, sys.stderr):
    try:
        _flujo.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

RAIZ = Path(__file__).resolve().parent
DIR_ENTRADAS = RAIZ / "entradas"
DIR_SALIDAS = RAIZ / "salidas"

# Archivos de entrada que el proyecto necesita: nombre esperado y descripcion.
# El panel de control usa esta lista para verificar y cargar los insumos.
INSUMOS = [
    ("NIELSEN_ANTIGRIPALES.parquet", "Panel Nielsen, mercado antigripal"),
    ("NIELSEN_BUCO.parquet", "Panel Nielsen, mercado bucofaríngeo"),
    ("Maestra.xlsx", "Catálogo maestro de productos"),
    ("DELTAIN_IQVIA_Clientes_Especiales.xlsx", "Colocación al distribuidor (ERP)"),
]


def entrada(nombre):
    """
    Ruta de un archivo de entrada.

    Lo busca en entradas/. Si no esta ahi pero si en la raiz del proyecto, que
    era la ubicacion anterior, usa ese para no romper una instalacion existente.
    Si no esta en ninguna, devuelve la ruta en entradas/, para que el mensaje
    de error indique donde debe colocarse.
    """
    en_entradas = DIR_ENTRADAS / nombre
    if en_entradas.exists():
        return en_entradas
    en_raiz = RAIZ / nombre
    if en_raiz.exists():
        return en_raiz
    return en_entradas


def ubicacion(nombre):
    """'entradas', 'raiz' o None, segun donde se encuentre el archivo."""
    if (DIR_ENTRADAS / nombre).exists():
        return "entradas"
    if (RAIZ / nombre).exists():
        return "raiz"
    return None


def no_encontrado(ruta):
    """Error con instrucciones claras cuando falta un archivo de entrada."""
    return FileNotFoundError(
        f"No se encontro el archivo: {Path(ruta).name}\n"
        f"Colocalo en la carpeta: {DIR_ENTRADAS}\n"
        "Tambien puedes cargarlo desde el panel de control, con el boton 'Cargar'."
    )
