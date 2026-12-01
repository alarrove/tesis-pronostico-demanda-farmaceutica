"""
Pipeline de preparacion - panel Nielsen (sell-out)
Trabajo Integrador | Universidad del Valle

Convierte los archivos crudos de Nielsen en la serie de trabajo, aplicando todas
las decisiones metodologicas como parametros y no como codigo embebido.

Novedades de esta version:
  - Admite VARIOS archivos Nielsen (antigripales, bucofaringeo, ...) y los
    unifica en una sola serie, conservando el mercado de origen como dimension.
  - Integra el catalogo maestro y expone el nivel de MARCA, que es el agrupador
    comun con el ERP y el que exige el OE3.

Salida: dataframe con una fila por (mercado, codigo, subcanal, mes) y columnas
PESOS, DOSIS, MARCA y SUBSEGMENTO, mas un precio implicito.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rutas import entrada, no_encontrado

# ---------------------------------------------------------------------------
# PARAMETROS
# ---------------------------------------------------------------------------

PARAMS = {
    # Archivos Nielsen a unificar. La clave es el nombre del mercado y queda
    # como columna MERCADO en la salida. Los codigos no se solapan entre
    # archivos, por lo que la union no genera doble conteo.
    "rutas": {
        "Antigripales": entrada("NIELSEN_ANTIGRIPALES.parquet"),
        "Buco": entrada("NIELSEN_BUCO.parquet"),
    },

    # Subcanales que entran al analisis. Minimercados y Superetes se excluyen:
    # dejan de reportar en jun-2023, el mismo mes en que aparecen los registros
    # sin homologar, y su inclusion introduce un quiebre artificial.
    "subcanales": [
        "Autos Cadena",
        "Autos Indep",
        "Droguerias Cadena",
        "Droguerias Oper Indep",
        "Tradicional",
    ],

    # Nivel de agregacion. El archivo de antigripales trae dos y NO son
    # acumulables: sumarlos duplica el valor. 'PRESENTACION UNIF.' es el unico
    # con historia completa.
    "level": "PRESENTACION UNIF.",

    # Ventana temporal de modelado.
    #
    # A nivel de CODIGO la serie se fractura en 2018, porque el proveedor
    # recodifico sus productos sin reconstruir la historia: de 388 codigos con
    # venta, solo 68 cruzan ese corte. Por eso el modelado por codigo arranca
    # en 2018.
    #
    # A nivel de MARCA, en cambio, el catalogo maestro une ambas codificaciones
    # y la historia es continua desde 2006. Para trabajar por marca puede
    # ponerse mes_inicio en None y disponer de los 247 meses.
    "mes_inicio": "2018-01-01",
    "mes_fin": None,

    # Meses reservados para validacion fuera de muestra. Las decisiones de
    # modelado (variables, atipicos, estacionalidad) deben tomarse SIN mirarlos.
    "meses_backtesting": 18,

    # Los ceros representan ausencia de venta reportada, no dato faltante.
    # No hay evacuacion en el segmento, por lo que se conservan como cero real.
    "ceros_son_venta_cero": True,

    # Catalogo maestro. Traduce el codigo del panel a marca y subsegmento, y
    # es el que une la historia anterior y posterior a la recodificacion.
    "ruta_maestra": entrada("Maestra.xlsx"),
    "origen_maestra": "NIELSEN",        # valor de la columna ORIGEN a filtrar
    "col_maestra_codigo": "COD_FUENTE",
    "col_maestra_marca": "CORP_MARCA",
    "col_maestra_subsegmento": "CORP_SUB_SEGMENTO",
    "etiqueta_sin_marca": "(sin homologar)",
}


@dataclass
class Serie:
    datos: pd.DataFrame            # mercado x codigo x subcanal x mes
    total: pd.DataFrame            # serie agregada mensual
    corte_backtesting: pd.Timestamp
    descartes: dict = field(default_factory=dict)

    @property
    def entrenamiento(self) -> pd.DataFrame:
        return self.total[self.total["mes"] < self.corte_backtesting]

    @property
    def validacion(self) -> pd.DataFrame:
        return self.total[self.total["mes"] >= self.corte_backtesting]

    def por_marca(self, excluir_sin_homologar: bool = True) -> pd.DataFrame:
        """Serie mensual por marca, que es el nivel de cruce con el ERP."""
        d = self.datos
        if "MARCA" not in d.columns:
            raise ValueError("La serie no tiene MARCA. Configura 'ruta_maestra'.")
        if excluir_sin_homologar:
            d = d[d["MARCA"] != PARAMS["etiqueta_sin_marca"]]
        return (d.groupby(["MARCA", "mes"])[["PESOS", "DOSIS"]].sum()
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
    faltan = [c for c in (cod, marca) if c not in m.columns]
    if faltan:
        raise KeyError(f"El catalogo maestro no tiene las columnas {faltan}. "
                       f"Tiene: {list(m.columns)[:15]}")

    cols = [cod, marca] + ([sub] if sub and sub in m.columns else [])
    m = m[cols].dropna(subset=[cod, marca]).drop_duplicates()
    m[cod] = m[cod].astype(str)

    dup = m[m.duplicated(cod, keep=False)]
    if len(dup):
        raise ValueError(
            f"{dup[cod].nunique()} codigos mapean a mas de una marca en el catalogo. "
            "Debe ser una relacion de muchos a uno."
        )

    ren = {cod: "COD_FUENTE", marca: "MARCA"}
    if sub and sub in m.columns:
        ren[sub] = "SUBSEGMENTO"
    return m.rename(columns=ren)


def preparar(params: dict = None) -> Serie:
    p = {**PARAMS, **(params or {})}
    descartes = {}

    # 1. Lectura y union de los archivos Nielsen
    partes, filas_origen = [], 0
    for mercado, ruta in p["rutas"].items():
        ruta = Path(ruta)
        if not ruta.exists():
            raise no_encontrado(ruta)
        d = pd.read_parquet(ruta)
        filas_origen += len(d)
        d["MERCADO"] = mercado
        partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    descartes["filas_origen"] = filas_origen
    descartes["archivos"] = len(p["rutas"])

    solapados = int((df.groupby("COD_FUENTE")["MERCADO"].nunique() > 1).sum())
    if solapados:
        print(f"Aviso: {solapados} codigos aparecen en mas de un archivo. "
              "Revisar posible doble conteo.")
    descartes["codigos_solapados"] = solapados

    df["mes"] = pd.to_datetime(df["PERIODO"], format="%Y%m")
    df["valor"] = pd.to_numeric(df["PERIODO_VALOR"], errors="coerce")
    df["COD_FUENTE"] = df["COD_FUENTE"].astype(str)

    # 2. Nivel de agregacion
    antes = len(df)
    df = df[df["LEVEL"] == p["level"]]
    descartes["descartadas_por_level"] = antes - len(df)

    # 3. Subcanales
    antes = len(df)
    df = df[df["SUBCANAL_TQ"].isin(p["subcanales"])]
    descartes["descartadas_por_subcanal"] = antes - len(df)

    # 4. Ventana temporal
    if p["mes_inicio"]:
        df = df[df["mes"] >= pd.Timestamp(p["mes_inicio"])]
    if p["mes_fin"]:
        df = df[df["mes"] <= pd.Timestamp(p["mes_fin"])]

    # 5. Pesos y Dosis a columnas
    ancho = (df.pivot_table(index=["MERCADO", "COD_FUENTE", "SUBCANAL_TQ", "mes"],
                            columns="VARIABLE", values="valor", aggfunc="sum")
               .reset_index()
               .rename(columns={"Pesos": "PESOS", "Dosis": "DOSIS"}))
    ancho.columns.name = None
    for c in ("PESOS", "DOSIS"):
        if c not in ancho.columns:
            ancho[c] = 0.0
        ancho[c] = ancho[c].fillna(0.0)
    ancho["PRECIO_IMPLICITO"] = (ancho["PESOS"] / ancho["DOSIS"]).where(ancho["DOSIS"] > 0)

    # 6. Catalogo maestro
    if p.get("ruta_maestra"):
        m = _leer_maestra(p)
        antes = len(ancho)
        ancho = ancho.merge(m, on="COD_FUENTE", how="left")
        assert len(ancho) == antes, "El merge con la maestra duplico filas."

        sin = ancho["MARCA"].isna()
        descartes["codigos_sin_marca"] = int(ancho.loc[sin, "COD_FUENTE"].nunique())
        descartes["cobertura_maestra_valor_%"] = round(
            ancho.loc[~sin, "PESOS"].sum() / ancho["PESOS"].sum() * 100, 1
        ) if ancho["PESOS"].sum() else 0.0
        ancho["MARCA"] = ancho["MARCA"].fillna(p["etiqueta_sin_marca"])
        if "SUBSEGMENTO" in ancho.columns:
            ancho["SUBSEGMENTO"] = ancho["SUBSEGMENTO"].fillna(p["etiqueta_sin_marca"])
        descartes["marcas"] = int(
            ancho.loc[ancho["MARCA"] != p["etiqueta_sin_marca"], "MARCA"].nunique())

    descartes["filas_resultado"] = len(ancho)
    descartes["codigos"] = ancho["COD_FUENTE"].nunique()
    descartes["meses"] = ancho["mes"].nunique()
    descartes["negativos_pesos"] = int((ancho["PESOS"] < 0).sum())

    # 7. Serie agregada
    total = (ancho.groupby("mes")
                  .agg(PESOS=("PESOS", "sum"), DOSIS=("DOSIS", "sum"),
                       codigos_activos=("COD_FUENTE", "nunique"))
                  .reset_index())
    activos = (ancho[ancho["PESOS"] != 0].groupby("mes")["COD_FUENTE"]
               .nunique().rename("codigos_con_venta"))
    total = total.merge(activos, on="mes", how="left")
    total["PRECIO_IMPLICITO"] = (total["PESOS"] / total["DOSIS"]).where(total["DOSIS"] > 0)

    meses_ord = sorted(total["mes"])
    corte = meses_ord[-p["meses_backtesting"]] if p["meses_backtesting"] else meses_ord[-1]

    return Serie(ancho, total, corte, descartes)


def verificar_continuidad_marca(serie: Serie, corte="2018-01-01") -> pd.DataFrame:
    """
    Comprueba si el catalogo maestro une la historia a nivel de marca.

    Nota: ejecutar sobre una serie preparada con mes_inicio=None; de lo contrario
    no hay datos anteriores al corte y todas apareceran como posteriores.
    """
    if "MARCA" not in serie.datos.columns:
        raise ValueError("La serie no tiene columna MARCA. Configura 'ruta_maestra'.")

    corte = pd.Timestamp(corte)
    d = serie.datos[(serie.datos["PESOS"] != 0) &
                    (serie.datos["MARCA"] != PARAMS["etiqueta_sin_marca"])]
    g = d.groupby("MARCA").agg(
        primer_mes=("mes", "min"), ultimo_mes=("mes", "max"),
        meses=("mes", "nunique"), codigos=("COD_FUENTE", "nunique"),
        valor=("PESOS", "sum"))
    g["antes_del_corte"] = d[d["mes"] < corte].groupby("MARCA")["mes"].nunique()
    g["desde_el_corte"] = d[d["mes"] >= corte].groupby("MARCA")["mes"].nunique()
    g[["antes_del_corte", "desde_el_corte"]] = (
        g[["antes_del_corte", "desde_el_corte"]].fillna(0).astype(int))

    g["estado"] = "Historia unida"
    g.loc[g["antes_del_corte"] == 0, "estado"] = "Solo posterior a la recodificacion"
    g.loc[g["desde_el_corte"] == 0, "estado"] = "Solo anterior a la recodificacion"
    g["valor_%"] = (g["valor"] / g["valor"].sum() * 100).round(2)

    return g.sort_values("valor", ascending=False).reset_index()


if __name__ == "__main__":
    s = preparar()
    for k, v in s.descartes.items():
        print(f"{k:28s}: {v:,}" if isinstance(v, int) else f"{k:28s}: {v}")
    print(f"\nCorte backtesting: {s.corte_backtesting:%Y-%m}")
    print(f"Entrenamiento: {len(s.entrenamiento)} meses | "
          f"Validacion: {len(s.validacion)} meses")

    if "MERCADO" in s.datos.columns:
        v = s.datos.groupby("MERCADO")["PESOS"].sum()
        print("\nParticipacion por mercado:")
        print((v / v.sum() * 100).round(1).to_string())

    if "MARCA" in s.datos.columns:
        print("\nContinuidad a nivel de marca (sobre la serie completa):")
        c = verificar_continuidad_marca(preparar({"mes_inicio": None}))
        print(c["estado"].value_counts().to_string())
        print("\nvalor por estado (%):")
        print(c.groupby("estado")["valor_%"].sum().round(1).to_string())
