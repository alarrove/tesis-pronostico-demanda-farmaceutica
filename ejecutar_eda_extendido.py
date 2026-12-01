"""
Ejecutor del analisis exploratorio extendido
Trabajo Integrador | Universidad del Valle

Corre los cuatro bloques de eda_extendido.py e imprime los resultados en
consola. Opcionalmente los exporta a un Excel con una hoja por bloque.

Requiere en la misma carpeta:
    pipeline_nielsen.py, eda_extendido.py, NIELSEN_ANTIGRIPALES.parquet

Uso:
    python ejecutar_eda_extendido.py
"""

import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

from pipeline_nielsen import preparar
import anonimizacion as anon
from eda_extendido import (descomponer_crecimiento, comparar_pesos_dosis,
                           analisis_temporal, perfilar_panel,
                           estacionalidad_por_canal, agrupar_series)

EXPORTAR_EXCEL = True
DIR_SALIDAS = Path("salidas")
SALIDA = DIR_SALIDAS / "eda_extendido.xlsx"


def titulo(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def main():
    s = preparar()
    # Todo el analisis se hace solo sobre entrenamiento: los meses reservados
    # para validacion no se inspeccionan en la fase exploratoria.
    datos = s.datos[s.datos["mes"] < s.corte_backtesting]
    total = s.entrenamiento.set_index("mes")

    print(f"Ventana de analisis : {total.index[0]:%Y-%m} a {total.index[-1]:%Y-%m} "
          f"({len(total)} meses de entrenamiento)")
    print(f"Reservado para validacion: {len(s.validacion)} meses "
          f"(desde {s.corte_backtesting:%Y-%m})")

    hojas = {}

    # ---------------------------------------------------------- Bloque A
    titulo("A. VALOR FRENTE A VOLUMEN")
    pv = comparar_pesos_dosis(total)
    comp = pd.DataFrame({"Serie en valor": pv["pesos"], "Serie en volumen": pv["dosis"]})
    print(comp.to_string())
    print(f"\nCrecimiento del precio implicito: {pv['precio_crecimiento_%']}%")
    hojas["A_valor_vs_volumen"] = comp.reset_index(names="Indicador")

    print("\nDescomposicion del crecimiento anual:")
    dc = descomponer_crecimiento(datos)
    print(dc.to_string(index=False))
    print("\nNota: los periodos con 'peso_canasta_%' bajo no son interpretables, "
          "porque el portafolio comparable cubre poco del valor del anio base.")
    hojas["A_descomposicion"] = dc

    # ---------------------------------------------------------- Bloque B
    titulo("B. ESTRUCTURA TEMPORAL")
    at = analisis_temporal(total["PESOS"])
    print(at["pruebas"].to_string(index=False))
    print(f"\nRezagos ACF significativos : {at['acf_significativos']}")
    print(f"Rezagos PACF significativos: {at['pacf_significativos']}")
    hojas["B_estacionariedad"] = at["pruebas"]

    # ---------------------------------------------------------- Bloque C
    titulo("C. HETEROGENEIDAD DEL PANEL")
    pp = perfilar_panel(datos)
    print(f"Series            : {pp['n_total']}")
    print(f"Indice de Gini    : {pp['gini']}")
    print(f"Concentracion     : {pp['n80']} series ({pp['pct80']}%) acumulan el 80% del valor")
    print(f"Rotacion          : {pp['nacen']} nacen y {pp['mueren']} dejan de vender "
          f"dentro de la ventana")
    patrones = pd.DataFrame({"Series": pp["patrones"], "% del valor": pp["patrones_valor"]})
    print("\nPatron de demanda (Syntetos-Boylan):")
    print(patrones.fillna(0).to_string())
    hojas["C_patrones"] = patrones.reset_index(names="Patron").fillna(0)
    perfil = pp["perfil"].copy()
    if anon.ACTIVA:
        # El codigo de producto es interno y el valor absoluto revela el tamano:
        # cada serie se identifica por su posicion y se conserva solo su peso relativo.
        perfil = perfil.drop(columns=["valor"])
        perfil["COD_FUENTE"] = [f"Serie {i:03d}" for i in range(1, len(perfil) + 1)]
        perfil = perfil.rename(columns={"COD_FUENTE": "serie"})
    hojas["C_perfil_series"] = perfil

    # ---------------------------------------------------------- Bloque D
    titulo("D. ESTACIONALIDAD POR CANAL Y AGRUPACION")
    ec = estacionalidad_por_canal(datos)
    print(ec.to_string())
    hojas["D_estacionalidad_canal"] = ec.reset_index(names="Mes")

    ag = agrupar_series(pp["panel"], pp["perfil"], k=3, top=40)
    if ag:
        print("\nAgrupacion de series por perfil estacional:")
        print(ag["resumen"].to_string(index=False))
        hojas["D_grupos"] = ag["resumen"]
        hojas["D_centros"] = ag["centros"].reset_index()
    else:
        print("\nNo hubo series suficientes para la agrupacion.")

    # ---------------------------------------------------------- Exportar
    if EXPORTAR_EXCEL:
        DIR_SALIDAS.mkdir(exist_ok=True)
        with pd.ExcelWriter(SALIDA, engine="openpyxl") as xl:
            for nombre, df in hojas.items():
                df.to_excel(xl, sheet_name=nombre[:31], index=False)
        print(f"\nResultados exportados a {SALIDA}")


if __name__ == "__main__":
    main()
