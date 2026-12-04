"""
app.py — App web del proyecto «Predicción de precios de casas»

Estima el precio de una vivienda de Ames (Iowa) con el modelo entrenado en
`prediccion_precios_casas.ipynb` y lo compara con las ventas reales de su barrio.

Archivos que usa (los genera el notebook):
  - modelo_precio_casas.joblib  -> pipeline completo (preprocesado + modelo)
  - metadatos_modelo.json       -> rangos de entrenamiento, barrios y métricas
  - reporte_metricas.csv        -> tabla comparativa de modelos
  - data/casas_ames.csv         -> ventas reales (para la comparación y los mapas)

Colores: .streamlit/config.toml

Ejecución:
    streamlit run app.py
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
RUTA_MODELO = BASE_DIR / "modelo_precio_casas.joblib"
RUTA_META = BASE_DIR / "metadatos_modelo.json"
RUTA_METRICAS = BASE_DIR / "reporte_metricas.csv"
RUTA_DATOS = BASE_DIR / "data" / "casas_ames.csv"

AMBAR = "#E0A21B"   # solo para marcar la casa que se está estimando (igual en los dos modos)

RANGOS_DEFECTO = {
    "area_m2": [31.0, 354.9],
    "habitaciones": [0.0, 6.0],
    "banos": [1.0, 7.0],
    "anio_construccion": [1872.0, 2010.0],
}

st.set_page_config(page_title="Predicción de precios de casas", page_icon="🏠", layout="wide")

# Colores del contenido propio (recuadro del precio, regla y mapas).
# Se mezclan con el color del texto (currentColor), así se ven bien en modo claro y oscuro
# sin tener que detectar el modo: en claro salen más oscuros y en oscuro, más claros.
VERDE = "#2E9E5B"
st.markdown(
    f"""
    <style>
    .block-container {{ max-width: 1150px; padding-top: 2rem; }}
    .resultado {{ --verde: {VERDE}; --fuerte: color-mix(in srgb, var(--verde) 75%, currentColor);
                  --suave: color-mix(in srgb, var(--verde) 22%, transparent);
                  --tenue: color-mix(in srgb, currentColor 62%, transparent);
                  border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
                  border-top: 4px solid var(--verde); border-radius: 6px; padding: 1.1rem 1.4rem 1.2rem 1.4rem; }}
    .resultado-etiqueta {{ color: var(--tenue); font-size: 0.95rem; }}
    .resultado-precio {{ color: var(--fuerte); font-size: 3rem; font-weight: 700; line-height: 1.15;
                         font-variant-numeric: tabular-nums; }}
    .resultado-detalle {{ font-size: 0.95rem; margin-top: 0.2rem; }}
    .comparacion {{ font-weight: 600; margin: 1.1rem 0 0.6rem 0; }}
    .regla {{ position: relative; height: 40px; border-bottom: 1px solid currentColor; }}
    .regla span {{ position: absolute; bottom: 0; }}
    .r-centro {{ height: 24px; background: var(--suave); }}
    .r-venta {{ width: 1px; height: 14px; background: var(--verde); opacity: 0.55; }}
    .r-mediana {{ width: 3px; height: 30px; margin-left: -1px; background: var(--fuerte); }}
    .r-casa {{ width: 4px; height: 44px; margin-left: -2px; background: {AMBAR}; border-radius: 2px; }}
    .regla-escala {{ display: flex; justify-content: space-between; color: var(--tenue); font-size: 0.8rem; margin-top: 0.25rem; }}
    .regla-leyenda {{ color: var(--tenue); font-size: 0.85rem; margin-top: 0.5rem; }}
    .punto {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 0.25rem 0 0.6rem;
              vertical-align: -1px; }}
    .punto.casa {{ background: {AMBAR}; margin-left: 0; }}
    .punto.mediana {{ background: var(--fuerte); }}
    .punto.venta {{ background: var(--verde); opacity: 0.55; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def html(fragmento: str) -> None:
    """Muestra HTML propio (se quita la sangría para que Markdown no lo tome como código)."""
    st.markdown("\n".join(linea.strip() for linea in fragmento.splitlines()), unsafe_allow_html=True)


def usd(valor: float) -> str:
    return f"${valor:,.0f}"


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_modelo(ruta: Path):
    return joblib.load(ruta)


@st.cache_data
def cargar_datos(ruta: Path):
    if not ruta.exists():
        return None
    return pd.read_csv(ruta).dropna(subset=["ubicacion", "precio"])


def zona_de_la_ciudad(dlat_km: float, dlon_km: float) -> str:
    if math.hypot(dlat_km, dlon_km) < 1.2:
        return "centro"
    zonas = ["este", "noreste", "norte", "noroeste", "oeste", "suroeste", "sur", "sureste"]
    return zonas[round(math.degrees(math.atan2(dlat_km, dlon_km)) / 45) % 8]


@st.cache_data
def resumen_barrios(datos: pd.DataFrame) -> pd.DataFrame:
    lat0, lon0 = datos["latitud"].mean(), datos["longitud"].mean()
    tabla = (datos.assign(precio_m2=datos["precio"] / datos["area_m2"])
             .groupby("ubicacion")
             .agg(ventas=("precio", "size"), mediana=("precio", "median"), precio_m2=("precio_m2", "median"),
                  lat=("latitud", "mean"), lon=("longitud", "mean"))
             .sort_values("mediana", ascending=False))
    tabla["zona"] = [zona_de_la_ciudad((la - lat0) * 111.0, (lo - lon0) * 111.0 * math.cos(math.radians(lat0)))
                     for la, lo in zip(tabla["lat"], tabla["lon"])]
    return tabla


def barrios_agrupados(modelo) -> set:
    """Barrios con pocas ventas que el modelo agrupa como «otros barrios»."""
    try:
        onehot = modelo.named_steps["preprocesador"].named_transformers_["cat"].named_steps["onehot"]
        infrecuentes = onehot.infrequent_categories_[2]   # tercera variable categórica: ubicacion
        return set(infrecuentes) if infrecuentes is not None else set()
    except (AttributeError, KeyError, IndexError):
        return set()


def rgb(color: str, alfa: int = 255) -> list:
    color = color.lstrip("#")
    return [int(color[i:i + 2], 16) for i in (0, 2, 4)] + [alfa]


def degradado(t: float) -> list:
    """Barrio barato -> verde transparente; barrio caro -> verde intenso (funciona en claro y oscuro)."""
    return rgb(VERDE, round(60 + 195 * t))


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
if not RUTA_MODELO.exists():
    st.error("No se encontró `modelo_precio_casas.joblib`. Ejecuta el notebook completo "
             "(la sección 7 guarda el modelo) y vuelve a abrir la app.")
    st.stop()

modelo = cargar_modelo(RUTA_MODELO)

meta = {}
if RUTA_META.exists():
    try:
        meta = json.loads(RUTA_META.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        meta = {}

rangos = {**RANGOS_DEFECTO, **meta.get("rangos", {})}
mae = meta.get("mae_test")
r2 = meta.get("r2_test")
nombre_modelo = meta.get("mejor_modelo", "Random Forest")

datos = cargar_datos(RUTA_DATOS)
hay_mapa = datos is not None and {"latitud", "longitud"} <= set(datos.columns)
barrios = resumen_barrios(datos) if hay_mapa else None
agrupados = barrios_agrupados(modelo)

zonas = meta.get("zonas") or (sorted(barrios.index) if barrios is not None else ["North Ames"])
zona_defecto = meta.get("zona_por_defecto")
indice_defecto = zonas.index(zona_defecto) if zona_defecto in zonas else 0

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("Predicción de precios de casas")
st.caption("Proyecto final de Inteligencia Artificial. Lisdania Diaz.")
st.write("Estima el precio de una casa en Ames, Iowa (EE. UU.), a partir de sus características.")
if meta.get("es_sintetico"):
    st.warning("Este modelo se entrenó con datos sintéticos. Ejecuta el notebook con los archivos de `data/`.")

tab_estimar, tab_barrios, tab_modelo = st.tabs(["Estimar precio", "Barrios", "Modelo"])

# ---------------------------------------------------------------------------
# Pestaña 1: estimar precio
# ---------------------------------------------------------------------------
with tab_estimar:
    col_datos, col_resultado = st.columns([5, 7], gap="large")

    with col_datos:
        st.subheader("Datos de la vivienda")
        ubicacion = st.selectbox("Barrio", zonas, index=indice_defecto)
        if barrios is not None and ubicacion in barrios.index:
            b = barrios.loc[ubicacion]
            n = int(b["ventas"])
            texto = (f"Zona {b['zona']} de Ames. {n} {'venta' if n == 1 else 'ventas'}, "
                     f"precio mediano {usd(b['mediana'])}.")
            if ubicacion in agrupados:
                texto += " Tiene pocas ventas: el modelo lo incluye en «otros barrios»."
            st.caption(texto)

        a_min, a_max = math.floor(rangos["area_m2"][0]), math.ceil(rangos["area_m2"][1])
        h_min, h_max = int(rangos["habitaciones"][0]), int(rangos["habitaciones"][1])
        b_min, b_max = float(rangos["banos"][0]), float(rangos["banos"][1])
        y_min, y_max = int(rangos["anio_construccion"][0]), int(rangos["anio_construccion"][1])

        area_m2 = st.slider("Área habitable (m²)", a_min, a_max, min(max(135, a_min), a_max))
        c1, c2 = st.columns(2)
        habitaciones = c1.slider("Habitaciones", h_min, h_max, min(max(3, h_min), h_max))
        banos = c2.slider("Baños", b_min, b_max, min(max(2.0, b_min), b_max), step=0.5, format="%.1f",
                          help="Un medio baño cuenta como 0.5.")
        anio = st.slider("Año de construcción", y_min, y_max, min(max(1995, y_min), y_max))
        c3, c4 = st.columns(2)
        garaje = c3.segmented_control("Garaje", ["Sí", "No"], default="Sí", required=True)
        jardin = c4.segmented_control("Jardín", ["Sí", "No"], default="No", required=True,
                                      help="En los datos de Ames se toma como jardín tener terraza exterior (deck).")

    entrada = pd.DataFrame([{
        "area_m2": float(area_m2),
        "habitaciones": int(habitaciones),
        "banos": float(banos),
        "anio_construccion": int(anio),
        "garaje": garaje,
        "jardin": jardin,
        "ubicacion": ubicacion,
    }])
    precio = float(modelo.predict(entrada)[0])

    with col_resultado:
        detalle = f"{usd(precio / area_m2)} por m²"
        if mae:
            detalle += f". Error medio del modelo: ±{usd(mae)}"

        regla = ""
        if datos is not None:
            ventas = datos.loc[datos["ubicacion"] == ubicacion, "precio"].to_numpy()
            if len(ventas):
                mediana = float(np.median(ventas))
                q1, q3 = np.percentile(ventas, [25, 75])
                dif = precio / mediana - 1
                if abs(dif) < 0.03:
                    comparacion = f"Similar a la mediana de {ubicacion} ({usd(mediana)})"
                else:
                    comparacion = (f"{abs(dif) * 100:.0f} % {'más' if dif > 0 else 'menos'} que la mediana "
                                   f"de {ubicacion} ({usd(mediana)})")
                lo, hi = min(ventas.min(), precio) * 0.96, max(ventas.max(), precio) * 1.04
                x = lambda v: 100 * (v - lo) / (hi - lo)
                marcas = "".join(f'<span class="r-venta" style="left:{x(v):.2f}%"></span>' for v in ventas)
                regla = f"""
                  <div class="comparacion">{comparacion}</div>
                  <div class="regla">
                    <span class="r-centro" style="left:{x(q1):.2f}%;width:{x(q3) - x(q1):.2f}%"></span>
                    {marcas}
                    <span class="r-mediana" style="left:{x(mediana):.2f}%"></span>
                    <span class="r-casa" style="left:{x(precio):.2f}%"></span>
                  </div>
                  <div class="regla-escala"><span>{usd(lo)}</span><span>{usd(hi)}</span></div>
                  <div class="regla-leyenda">
                    <span class="punto casa"></span>esta casa
                    <span class="punto mediana"></span>mediana del barrio
                    <span class="punto venta"></span>ventas reales ({len(ventas)})
                  </div>"""

        html(f"""
          <div class="resultado">
            <div class="resultado-etiqueta">Precio estimado</div>
            <div class="resultado-precio">{usd(precio)}</div>
            <div class="resultado-detalle">{detalle}</div>
            {regla}
          </div>""")

        if hay_mapa:
            st.write("")
            puntos = datos[["latitud", "longitud", "ubicacion"]]
            en_barrio = puntos["ubicacion"] == ubicacion
            st.pydeck_chart(
                pdk.Deck(
                    layers=[
                        pdk.Layer("ScatterplotLayer", data=puntos[~en_barrio], get_position="[longitud, latitud]",
                                  get_radius=22, radius_min_pixels=1.5, get_fill_color=[128, 140, 133, 110]),
                        pdk.Layer("ScatterplotLayer", data=puntos[en_barrio], get_position="[longitud, latitud]",
                                  get_radius=30, radius_min_pixels=3, get_fill_color=rgb(VERDE, 230)),
                    ],
                    initial_view_state=pdk.ViewState(latitude=float(puntos["latitud"].mean()),
                                                     longitude=float(puntos["longitud"].mean()), zoom=11.6),
                    map_style=None,   # sin estilo fijo: Streamlit usa un mapa claro u oscuro según el modo
                ),
                height=290,
            )
            st.caption(f"En verde, las casas vendidas en {ubicacion}.")

# ---------------------------------------------------------------------------
# Pestaña 2: barrios
# ---------------------------------------------------------------------------
with tab_barrios:
    if barrios is None:
        st.info("Falta `data/casas_ames.csv`. Se genera al ejecutar el notebook.")
    else:
        st.write(f"Precio mediano de venta de los {len(barrios)} barrios de Ames. "
                 "En el mapa, un verde más intenso significa más caro y un círculo más grande, más ventas.")
        col_mapa, col_tabla = st.columns([6, 5], gap="large")
        with col_mapa:
            mapa = barrios.reset_index()
            minimo, maximo = mapa["mediana"].min(), mapa["mediana"].max()
            mapa["color"] = [degradado((m - minimo) / (maximo - minimo)) for m in mapa["mediana"]]
            mapa["radio"] = 90 + 22 * np.sqrt(mapa["ventas"])
            mapa["mediana_txt"] = mapa["mediana"].map(usd)
            st.pydeck_chart(
                pdk.Deck(
                    layers=[pdk.Layer("ScatterplotLayer", data=mapa, get_position="[lon, lat]",
                                      get_radius="radio", get_fill_color="color", get_line_color=[255, 255, 255, 140],
                                      stroked=True, line_width_min_pixels=1, pickable=True)],
                    initial_view_state=pdk.ViewState(latitude=float(mapa["lat"].mean()),
                                                     longitude=float(mapa["lon"].mean()), zoom=11.4),
                    map_style=None,   # sin estilo fijo: Streamlit usa un mapa claro u oscuro según el modo
                    tooltip={"html": "<b>{ubicacion}</b><br/>Mediana: {mediana_txt}<br/>Ventas: {ventas}"},
                ),
                height=460,
            )
        with col_tabla:
            tabla = barrios.reset_index()[["ubicacion", "mediana", "precio_m2", "ventas"]].copy()
            tabla["mediana"] = (tabla["mediana"] / 1000).round().astype(int)
            tabla["precio_m2"] = tabla["precio_m2"].map(usd)
            st.dataframe(
                tabla, hide_index=True, height=460,
                column_config={
                    "ubicacion": st.column_config.TextColumn("Barrio"),
                    "mediana": st.column_config.ProgressColumn("Mediana", format="$%dk", min_value=0,
                                                               max_value=int(tabla["mediana"].max())),
                    "precio_m2": st.column_config.TextColumn("Por m²"),
                    "ventas": st.column_config.NumberColumn("Ventas"),
                },
            )

# ---------------------------------------------------------------------------
# Pestaña 3: modelo
# ---------------------------------------------------------------------------
with tab_modelo:
    col_texto, col_tabla = st.columns([5, 6], gap="large")
    with col_texto:
        st.markdown("#### Datos")
        st.write("Dataset abierto *Ames Housing* (De Cock, 2011): ventas de viviendas en Ames, Iowa, "
                 f"entre 2006 y 2010{f' ({len(datos):,} casas)' if datos is not None else ''}. "
                 "Precios en dólares de esa época.")
        st.markdown("#### Modelo")
        texto_modelo = (f"Se compararon cinco modelos con validación cruzada: regresión lineal, árbol de decisión, "
                        f"Random Forest, Ridge y Lasso. El mejor fue **{nombre_modelo}**")
        if r2 and mae:
            texto_modelo += f", con R² = {r2:.2f} y un error medio de {usd(mae)} por casa."
        st.markdown(texto_modelo)
        st.markdown("#### Limitaciones")
        st.write("Se equivoca más con las casas caras y suele darles un precio menor al real. "
                 "Solo es fiable dentro de los rangos con los que se entrenó.")
    with col_tabla:
        if RUTA_METRICAS.exists():
            metricas = pd.read_csv(RUTA_METRICAS)
            for columna in ["RMSE_CV", "RMSE", "MAE"]:
                if columna in metricas:
                    metricas[columna] = metricas[columna].map(usd)
            st.markdown("#### Comparación de modelos")
            st.dataframe(
                metricas, hide_index=True,
                column_config={
                    "RMSE_CV": st.column_config.TextColumn("RMSE (CV)", help="Validación cruzada: criterio de elección."),
                    "RMSE": st.column_config.TextColumn("RMSE"),
                    "MAE": st.column_config.TextColumn("MAE"),
                    "R²": st.column_config.NumberColumn("R²", format="%.3f"),
                },
            )
            st.caption("RMSE, MAE y R² medidos en el conjunto de prueba.")
