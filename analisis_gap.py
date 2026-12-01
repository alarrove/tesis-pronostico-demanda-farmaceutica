"""
Analisis del desacoplamiento entre colocacion y evacuacion (OE3)
Trabajo Integrador | Universidad del Valle

Cuantifica la brecha entre lo que la compania coloca en el canal (sell-in, ERP)
y lo que el consumidor compra en el punto de venta (sell-out, panel Nielsen),
al nivel de marca, que es el agrupador comun entre ambas fuentes.

Condiciones de validez que el modulo verifica y reporta:

  1. Mismo universo de canales. Ambas fuentes se restringen a los subcanales
     con correspondencia comercial interna. Sin esto, la diferencia observada
     mezclaria desacoplamiento real con diferencia de cobertura.
  2. Mismo periodo. Se interseca la ventana comun a las dos fuentes.
  3. Marcas presentes en ambas. El panel mide el mercado completo, incluidos
     los competidores; el ERP solo el portafolio propio. La interseccion son
     las marcas de la compania medidas por el panel.

La brecha se calcula sobre UNIDADES y no sobre valor, porque el valor del panel
y el del ERP responden a precios distintos (precio al consumidor frente a
precio de venta al distribuidor) y su cociente no es interpretable.

Uso:
    python analisis_gap.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import pipeline_nielsen as pn
import pipeline_deltain as pd_in
import anonimizacion as anon

DIR_SALIDAS = Path("salidas")
SALIDA = DIR_SALIDAS / "analisis_gap.xlsx"

# Meses minimos para que una marca entre al analisis
MIN_MESES = 36
# Meses de la base de indexacion (primer anio comun)
BASE_MESES = 12


# ---------------------------------------------------------------- preparacion

def construir(mes_inicio="2018-01-01"):
    sell_out = pn.preparar({"mes_inicio": mes_inicio})
    sell_in = pd_in.preparar({"mes_inicio": mes_inicio})

    so = sell_out.por_marca()
    si = sell_in.por_marca()

    # Ventana comun a ambas fuentes
    ini = max(so["mes"].min(), si["mes"].min())
    fin = min(so["mes"].max(), si["mes"].max())
    so = so[(so["mes"] >= ini) & (so["mes"] <= fin)]
    si = si[(si["mes"] >= ini) & (si["mes"] <= fin)]

    comunes = sorted(set(so["MARCA"]) & set(si["MARCA"]))

    contexto = {
        "ventana": (ini, fin),
        "marcas_panel": so["MARCA"].nunique(),
        "marcas_erp": si["MARCA"].nunique(),
        "marcas_comunes": comunes,
        "cobertura_erp_%": round(
            si[si["MARCA"].isin(comunes)]["VENTA"].sum() / si["VENTA"].sum() * 100, 1),
        "cobertura_panel_%": round(
            so[so["MARCA"].isin(comunes)]["PESOS"].sum() / so["PESOS"].sum() * 100, 1),
        "universo_canales": pn.PARAMS["subcanales"],
        "valor_comparable_erp_%": sell_in.descartes.get("valor_universo_comparable_%"),
    }
    return so, si, contexto


# ---------------------------------------------------------------- analisis

def brecha_marca(so: pd.DataFrame, si: pd.DataFrame, marca: str) -> pd.DataFrame:
    """Serie mensual de la brecha para una marca, en unidades indexadas."""
    a = so[so["MARCA"] == marca].set_index("mes")["DOSIS"]
    b = si[si["MARCA"] == marca].set_index("mes")["UE"]
    j = pd.concat([a.rename("sell_out"), b.rename("sell_in")], axis=1).dropna()
    j = j[(j["sell_out"] > 0) & (j["sell_in"] != 0)]
    if len(j) < MIN_MESES:
        return pd.DataFrame()

    base_out = j["sell_out"].iloc[:BASE_MESES].mean()
    base_in = j["sell_in"].iloc[:BASE_MESES].mean()
    j["idx_sell_out"] = j["sell_out"] / base_out * 100
    j["idx_sell_in"] = j["sell_in"] / base_in * 100
    j["brecha_pp"] = j["idx_sell_in"] - j["idx_sell_out"]

    # Razon acumulada a 12 meses: menos sensible al ruido mensual que el cociente
    j["ratio_12m"] = (j["sell_in"].rolling(12).sum() /
                      j["sell_out"].rolling(12).sum())
    return j


# Marcas por debajo de este peso en la colocacion se reportan en anexo: sus
# series son pequenas y ruidosas, y no sostienen una lectura de la brecha.
PESO_MINIMO_COLOCACION = 1.0


def resumir(so, si, marcas) -> tuple:
    """
    Resume la brecha por marca. Si la anonimizacion esta activa, las marcas
    salen con alias en todas las salidas: resumen, tabla anual y series.
    """
    anon.registrar_marcas(marcas)
    total_colocado = si[si["MARCA"].isin(marcas)]["UE"].sum()

    filas, anuales, series = [], [], {}
    for mk in marcas:
        j = brecha_marca(so, si, mk)
        if j.empty:
            continue
        peso = round(si[si["MARCA"] == mk]["UE"].sum() / total_colocado * 100, 2) \
            if total_colocado else 0.0
        alias = anon.marca(mk)
        j.attrs["peso_colocacion"] = peso
        series[alias] = j
        mk = alias

        an = j.resample("YE")[["idx_sell_out", "idx_sell_in", "brecha_pp"]].mean()
        an["MARCA"] = mk
        an["anio"] = an.index.year
        anuales.append(an.reset_index(drop=True))

        # La mediana resiste los meses de colocacion casi nula, que producen
        # brechas extremas no interpretables.
        filas.append({
            "Marca": mk,
            "Meses": len(j),
            "Brecha mediana (pp)": round(j["brecha_pp"].median(), 1),
            "Brecha media (pp)": round(j["brecha_pp"].mean(), 1),
            "Razon 12m final": round(j["ratio_12m"].dropna().iloc[-1], 3)
                               if j["ratio_12m"].notna().any() else np.nan,
            "Correlacion mensual": round(j["sell_in"].corr(j["sell_out"]), 3),
            "Correlacion interanual": round(
                j["sell_in"].pct_change(12).corr(j["sell_out"].pct_change(12)), 3),
            "Meses con sobrecolocacion (%)": round((j["brecha_pp"] > 0).mean() * 100, 1),
            "Peso en la colocacion (%)": peso,
            "Principal": peso >= PESO_MINIMO_COLOCACION,
        })

    resumen = pd.DataFrame(filas).sort_values("Peso en la colocacion (%)", ascending=False)
    # Las series se ordenan igual que el resumen: de mayor a menor colocacion
    series = {k: series[k] for k in resumen["Marca"]}
    anual = (pd.concat(anuales).pivot(index="anio", columns="MARCA", values="brecha_pp").round(1)
             if anuales else pd.DataFrame())
    return resumen, anual, series


# ---------------------------------------------------------------- ejecucion

def main():
    print("Preparando ambas fuentes...")
    so, si, ctx = construir()
    ini, fin = ctx["ventana"]

    print(f"\nVentana comun       : {ini:%Y-%m} a {fin:%Y-%m}")
    print(f"Universo de canales : {', '.join(ctx['universo_canales'])}")
    print(f"  El ERP conserva el {ctx['valor_comparable_erp_%']}% de su valor "
          f"tras alinear el universo de canales.")
    print(f"\nMarcas en el panel  : {ctx['marcas_panel']} (mercado completo)")
    print(f"Marcas en el ERP    : {ctx['marcas_erp']} (portafolio propio)")
    anon.registrar_marcas(ctx["marcas_comunes"])
    visibles = [anon.marca(m) for m in ctx["marcas_comunes"]]
    print(f"Marcas comparables  : {len(visibles)} -> {visibles}")
    print(f"  Cubren el {ctx['cobertura_erp_%']}% de la colocacion y el "
          f"{ctx['cobertura_panel_%']}% del mercado medido.")

    resumen, anual, series = resumir(so, si, ctx["marcas_comunes"])

    print("\n" + "=" * 78)
    print("BRECHA ENTRE COLOCACION Y EVACUACION, POR MARCA")
    print("=" * 78)
    print(resumen.to_string(index=False))

    if not anual.empty:
        print("\nBrecha anual en puntos (positivo = se coloca mas de lo que se evacua):")
        print(anual.to_string())

    print("\nLectura: una brecha positiva sostenida indica acumulacion de inventario "
          "en el canal;\nuna negativa indica que el canal evacua mas de lo que recibe, "
          "lo que puede\nanticipar desabastecimiento.")

    DIR_SALIDAS.mkdir(exist_ok=True)
    # Con anonimizacion, el Excel no lleva niveles absolutos de unidades ni el
    # peso de cada marca en la colocacion: solo indices, brechas y razones.
    absolutas = ["sell_out", "sell_in"] if anon.ACTIVA else []
    res_x = resumen.drop(columns=["Peso en la colocacion (%)"]) if anon.ACTIVA else resumen
    with pd.ExcelWriter(SALIDA, engine="openpyxl") as xl:
        res_x.to_excel(xl, sheet_name="Resumen", index=False)
        if not anual.empty:
            anual.to_excel(xl, sheet_name="Brecha_anual")
        for mk, j in series.items():
            j.drop(columns=absolutas).reset_index().to_excel(xl, sheet_name=mk[:31], index=False)
    print(f"\nResultados exportados a {SALIDA}")

    return resumen, anual, series, ctx


if __name__ == "__main__":
    main()
