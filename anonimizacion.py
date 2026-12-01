"""
Anonimizacion de resultados
Trabajo Integrador | Universidad del Valle

Concentra en un solo lugar las reglas de confidencialidad acordadas con el
director, para que todas las salidas del proyecto (informes, graficas y tablas)
se generen anonimizadas de origen y no haya que corregirlas a mano.

Reglas:
  1. Marcas. Toda marca se reemplaza por un alias (Marca A, Marca B, ...).
     El orden es alfabetico sobre el nombre real, para que la letra no revele
     el tamano de la marca.
  2. Compania. Se menciona como "una farmaceutica colombiana".
  3. Codigos internos. Ni codigos de producto del panel o del ERP, ni codigos
     de subcanal del ERP aparecen en ninguna salida.
  4. Valores sensibles. Los niveles absolutos de unidades, valor o precio se
     expresan como indice, base 100 = promedio del primer anio de la serie
     mostrada. Las metricas relativas se conservan: porcentajes de error,
     variaciones, razones y correlaciones no revelan el tamano del negocio.
  5. Participaciones de mercado. No se reportan para marcas propias, porque
     una participacion lider identifica a la marca aunque tenga alias.

Se conservan, por ser publicos o genericos: el nombre de Nielsen como
proveedor, los nombres de los mercados (antigripal y bucofaringeo) y los
nombres estandar de los canales.

La correspondencia entre alias y nombre real se guarda en
salidas/privado/mapa_anonimizacion.csv, que es de uso interno y NO debe
adjuntarse al documento ni compartirse.

Para generar salidas con nombres reales, de uso interno, poner ACTIVA = False.
"""

from pathlib import Path

import pandas as pd

ACTIVA = True

NOMBRE_COMPANIA = "una farmacéutica colombiana"
ETIQUETA_INDICE = "Índice (base 100 = primer año)"

DIR_PRIVADO = Path("salidas") / "privado"
ARCHIVO_MAPA = DIR_PRIVADO / "mapa_anonimizacion.csv"

_mapa = {}


def _letra(i):
    """A, B, ..., Z, AA, AB, ... por si alguna vez hay mas de 26 marcas."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def registrar_marcas(nombres):
    """
    Asigna alias a un conjunto de marcas y guarda la correspondencia privada.
    Llamar con el conjunto completo antes de anonimizar, para que el alias de
    cada marca no dependa del orden en que aparece.
    """
    global _mapa
    reales = sorted({str(n) for n in nombres if pd.notna(n)})
    _mapa = {real: f"Marca {_letra(i)}" for i, real in enumerate(reales)}
    DIR_PRIVADO.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"alias": list(_mapa.values()), "nombre_real": list(_mapa.keys())}
                 ).to_csv(ARCHIVO_MAPA, index=False)
    return dict(_mapa)


def marca(nombre):
    """Alias de una marca si la anonimizacion esta activa; el nombre real si no."""
    if not ACTIVA:
        return nombre
    if nombre not in _mapa:
        # Una marca no registrada se agrega al final, sin reordenar las demas
        _mapa[nombre] = f"Marca {_letra(len(_mapa))}"
    return _mapa[nombre]


def marcas_df(df, columna="Marca"):
    """Reemplaza la columna de marca de un dataframe por su alias."""
    if not ACTIVA or columna not in df.columns:
        return df
    out = df.copy()
    out[columna] = out[columna].map(marca)
    return out


def indice(serie, base_meses=12):
    """Convierte un nivel absoluto en indice, base 100 = promedio del primer anio."""
    if not ACTIVA:
        return serie
    base = pd.Series(serie).iloc[:base_meses].mean()
    return serie / base * 100 if base else serie


def etiqueta_nivel(absoluta):
    """Etiqueta del eje para un nivel: la absoluta, o la de indice si se anonimiza."""
    return ETIQUETA_INDICE if ACTIVA else absoluta


def compania(nombre_real="la compañía"):
    return NOMBRE_COMPANIA if ACTIVA else nombre_real
