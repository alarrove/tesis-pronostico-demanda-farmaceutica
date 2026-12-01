"""
Pipeline de preparacion - colocacion DeltaIn (sell-in)
Trabajo Integrador | Universidad del Valle

Convierte el archivo de colocacion al distribuidor en una serie mensual
comparable con el panel Nielsen.

Tres transformaciones:

  1. De formato ancho a largo. El archivo trae un periodo por columna
     (201001 a 202609); aqui pasan a filas.
  2. Homologacion de subcanal. Los codigos numericos del ERP se traducen a la
     taxonomia interna, la misma que ya usa el panel.
  3. Cruce con el catalogo maestro para obtener marca y subsegmento.

Condicion de validez del OE3: ambas fuentes deben restringirse al MISMO
universo de canales. De lo contrario, la diferencia observada entre sell-in y
sell-out mezcla desacoplamiento real con diferencia de cobertura, y ambas cosas
no pueden separarse despues.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rutas import entrada, no_encontrado

# ---------------------------------------------------------------------------
# PARAMETROS
# ---------------------------------------------------------------------------

PARAMS = {
    "ruta": entrada("DELTAIN_IQVIA_Clientes_Especiales.xlsx"),
    "hoja": 0,

    # Equivalencia entre el subcanal del ERP y la taxonomia interna.
    # Varios codigos pueden apuntar al mismo subcanal.
    "mapa_subcanal": {
        90: "Droguerias Oper Indep",
        91: "Droguerias Cadena",
        92: "Droguerias Oper Indep",
        93: "Autos Indep",
        94: "Autos Cadena",
        95: "Panaleras",
        96: "Tradicional",
        97: "Tradicional",
        98: "Tradicional",
    },

    # Subcanales que entran al analisis. Debe coincidir con los del panel.
    # Panaleras se excluye por no tener contraparte en Nielsen.
    "subcanales": [
        "Autos Cadena",
        "Autos Indep",
        "Droguerias Cadena",
        "Droguerias Oper Indep",
        "Tradicional",
    ],

    # Nombres de las metricas en la columna VALORES del archivo.
    "col_valor": "VENTA",       # valor de la colocacion
    "col_unidades": "UE",       # unidades colocadas

    "mes_inicio": "2018-01-01",
    "mes_fin": None,

    # Catalogo maestro, lado ERP.
    "ruta_maestra": entrada("Maestra.xlsx"),
    "origen_maestra": "DELTAIN",
    "col_maestra_codigo": "COD_FUENTE",
    "col_maestra_marca": "CORP_MARCA",
    "col_maestra_subsegmento": "CORP_SUB_SEGMENTO",
    "etiqueta_sin_marca": "(sin homologar)",
}


@dataclass
class Colocacion:
    datos: pd.DataFrame
    total: pd.DataFrame
    descartes: dict = field(default_factory=dict)

    def por_marca(self, excluir_sin_homologar: bool = True) -> pd.DataFrame:
        d = self.datos
        if excluir_sin_homologar:
            d = d[d["MARCA"] != PARAMS["etiqueta_sin_marca"]]
        return (d.groupby(["MARCA", "mes"])[["VENTA", "UE"]].sum()
                 .reset_index().sort_values(["MARCA", "mes"]))


# ---------------------------------------------------------------------------

def _leer_maestra(p: dict) -> pd.DataFrame:
    ruta = Path(p["ruta_maestra"])
    if not ruta.exists():
        raise no_encontrado(ruta)
    m = (pd.read_excel(ruta) if ruta.suffix.lower().startswith(".xls")
         else pd.read_csv(ruta, sep=None, engine="python"))
    if p.get("origen_maestra") and "ORIGEN" in m.columns:
        m = m[m["ORIGEN"] == p["origen_maestra"]]

    cod, marca = p["col_maestra_codigo"], p["col_maestra_marca"]
    sub = p.get("col_maestra_subsegmento")
    cols = [cod, marca] + ([sub] if sub and sub in m.columns else [])
    m = m[cols].dropna(subset=[cod, marca]).drop_duplicates()
    m[cod] = m[cod].astype(str)
    if m.duplicated(cod).any():
        raise ValueError("Hay codigos que mapean a mas de una marca en el catalogo.")

    ren = {cod: "ID_ARTICULO", marca: "MARCA"}
    if sub and sub in m.columns:
        ren[sub] = "SUBSEGMENTO"
    return m.rename(columns=ren)


def preparar(params: dict = None) -> Colocacion:
    p = {**PARAMS, **(params or {})}
    ruta = Path(p["ruta"])
    if not ruta.exists():
        raise no_encontrado(ruta)

    df = pd.read_excel(ruta, sheet_name=p["hoja"])
    descartes = {"filas_origen": len(df)}

    # 1. Ancho a largo: las columnas de seis digitos son los periodos
    periodos = [c for c in df.columns if str(c).strip().isdigit() and len(str(c).strip()) == 6]
    if not periodos:
        raise ValueError("No se encontraron columnas de periodo con formato AAAAMM.")
    descartes["periodos_en_archivo"] = len(periodos)

    fijas = [c for c in df.columns if c not in periodos]
    largo = df.melt(id_vars=fijas, value_vars=periodos,
                    var_name="PERIODO", value_name="valor")
    largo["valor"] = pd.to_numeric(largo["valor"], errors="coerce").fillna(0.0)
    largo["mes"] = pd.to_datetime(largo["PERIODO"].astype(str), format="%Y%m")

    # 2. Metricas a columnas
    idx = [c for c in ("SUBCANAL", "ID_ARTICULO") if c in largo.columns] + ["mes"]
    ancho = (largo.pivot_table(index=idx, columns="VALORES", values="valor", aggfunc="sum")
                  .reset_index())
    ancho.columns.name = None
    for origen, destino in [(p["col_valor"], "VENTA"), (p["col_unidades"], "UE")]:
        if origen in ancho.columns and origen != destino:
            ancho = ancho.rename(columns={origen: destino})
        if destino not in ancho.columns:
            ancho[destino] = 0.0
        ancho[destino] = ancho[destino].fillna(0.0)
    ancho["ID_ARTICULO"] = ancho["ID_ARTICULO"].astype(str)

    descartes["devoluciones_filas"] = int((ancho["VENTA"] < 0).sum())
    descartes["devoluciones_valor_%"] = round(
        abs(ancho.loc[ancho["VENTA"] < 0, "VENTA"].sum()) /
        ancho.loc[ancho["VENTA"] > 0, "VENTA"].sum() * 100, 2)

    # 3. Homologacion de subcanal
    ancho["SUBCANAL_TQ"] = ancho["SUBCANAL"].map(p["mapa_subcanal"])
    sin_mapa = ancho[ancho["SUBCANAL_TQ"].isna()]
    descartes["subcanales_sin_equivalencia"] = sorted(sin_mapa["SUBCANAL"].unique().tolist())
    descartes["valor_sin_equivalencia_%"] = round(
        sin_mapa["VENTA"].sum() / ancho["VENTA"].sum() * 100, 2) if len(ancho) else 0.0

    antes = ancho["VENTA"].sum()
    ancho = ancho[ancho["SUBCANAL_TQ"].isin(p["subcanales"])]
    descartes["valor_universo_comparable_%"] = round(
        ancho["VENTA"].sum() / antes * 100, 1) if antes else 0.0

    # 4. Ventana temporal
    if p["mes_inicio"]:
        ancho = ancho[ancho["mes"] >= pd.Timestamp(p["mes_inicio"])]
    if p["mes_fin"]:
        ancho = ancho[ancho["mes"] <= pd.Timestamp(p["mes_fin"])]

    # 5. Catalogo maestro
    if p.get("ruta_maestra"):
        m = _leer_maestra(p)
        n = len(ancho)
        ancho = ancho.merge(m, on="ID_ARTICULO", how="left")
        assert len(ancho) == n, "El merge con la maestra duplico filas."
        sin = ancho["MARCA"].isna()
        descartes["articulos_sin_marca"] = int(ancho.loc[sin, "ID_ARTICULO"].nunique())
        descartes["cobertura_maestra_valor_%"] = round(
            ancho.loc[~sin, "VENTA"].sum() / ancho["VENTA"].sum() * 100, 1)
        ancho["MARCA"] = ancho["MARCA"].fillna(p["etiqueta_sin_marca"])
        if "SUBSEGMENTO" in ancho.columns:
            ancho["SUBSEGMENTO"] = ancho["SUBSEGMENTO"].fillna(p["etiqueta_sin_marca"])
        descartes["marcas"] = int(
            ancho.loc[ancho["MARCA"] != p["etiqueta_sin_marca"], "MARCA"].nunique())

    descartes["filas_resultado"] = len(ancho)
    descartes["articulos"] = ancho["ID_ARTICULO"].nunique()
    descartes["meses"] = ancho["mes"].nunique()

    total = (ancho.groupby("mes")
                  .agg(VENTA=("VENTA", "sum"), UE=("UE", "sum"),
                       articulos=("ID_ARTICULO", "nunique"))
                  .reset_index())

    return Colocacion(ancho, total, descartes)


if __name__ == "__main__":
    c = preparar()
    for k, v in c.descartes.items():
        print(f"{k:32s}: {v:,}" if isinstance(v, int) else f"{k:32s}: {v}")
    print(f"\nPeriodo: {c.total.mes.min():%Y-%m} a {c.total.mes.max():%Y-%m}")
    print("\nParticipacion por subcanal (% del valor):")
    v = c.datos.groupby("SUBCANAL_TQ")["VENTA"].sum()
    print((v / v.sum() * 100).round(1).sort_values(ascending=False).to_string())
    vm = c.datos.groupby("MARCA")["VENTA"].sum()
    top = (vm / vm.sum() * 100).round(1).sort_values(ascending=False).head(8)
    import anonimizacion as anon
    if anon.ACTIVA:
        print(f"\nLas 8 marcas principales concentran el {top.sum():.1f}% del valor "
              "(nombres ocultos por anonimizacion).")
    else:
        print("\nTop 8 marcas (% del valor):")
        print(top.to_string())
