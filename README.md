# Predicción de Precios de Casas 

Proyecto universitario de **Inteligencia Artificial** de Lisdania Diaz: regresión tabular para estimar el **precio continuo** de una vivienda a partir de sus características (área, habitaciones, baños, año de construcción, garaje, jardín y ubicación).

**Datos reales y abiertos:** *Ames Housing* (De Cock, 2011, *Journal of Statistics Education*), con 2 930 ventas reales de viviendas en Ames, Iowa (EE. UU.), entre 2006 y 2010. Se usan 2 925 tras quitar las 5 casas de más de 4 000 pies² que recomienda el autor.

## Resultado

Los cinco modelos se compararon con la **misma validación cruzada de 5 folds sobre el train** y el ganador se eligió por `RMSE_CV`. El test (20 %, 585 casas) se miró una sola vez, solo para informar.

| Modelo | RMSE_CV (train) | RMSE (test) | MAE (test) | R² (test) |
|---|---|---|---|---|
| **Random Forest**  | **$30,713** | **$28,377** | **$18,544** | **0.887** |
| Ridge (CV) | $35,837 | $36,346 | $24,352 | 0.814 |
| Lasso (CV) | $35,846 | $36,337 | $24,341 | 0.814 |
| Regresión Lineal (línea base) | $35,848 | $36,334 | $24,331 | 0.814 |
| Árbol de decisión | $37,147 | $36,215 | $24,278 | 0.816 |

*(Ejecución con Python 3.13 y scikit-learn 1.9.1, semilla 42.)*

Hallazgos principales:

- El **Random Forest** reduce el error de la línea base un 22–24 % y explica el 89 % de la variabilidad del precio. Su error medio (≈ 18 500 USD) es alrededor del 10 % del precio medio.
- **Ridge y Lasso** no mejoran a la regresión lineal: su `alpha` óptimo queda dentro de la rejilla, pero no había sobreajuste que corregir.
- Por permutación, lo que más pesa es el **área**, seguida del **año de construcción** y los **baños**. La **ubicación** tiene efectos grandes en el modelo lineal (hasta ±70 000 USD entre barrios), pero comparte información con el año, porque los barrios caros son los nuevos.
- Los residuos muestran **heterocedasticidad**: el error crece con el precio y el modelo **subestima las casas caras**.

## Cumplimiento del enunciado

| Requisito | Dónde |
|---|---|
| Dataset tabular entero/flotante/categórico + prototipo de 10 filas | Notebook, secciones 1.1 y 1.2 |
| Ampliable con fuentes abiertas | *Ames Housing* (sección 1.2) |
| Regresión lineal como línea base, comparada con árbol, bosque y regularización | Sección 2 |
| RMSE, MAE y R² | Sección 3 |
| Modelo entrenado + análisis de residuos | Secciones 4 y 7 |
| Informe de qué características pesan más | Sección 5 |
| Extensiones: dataset real amplio, modelos no lineales, mapa de precios por zona | Secciones 1.2, 2 y 6 |

## Estructura del proyecto

```
proyecto_final_ia/
├── prediccion_precios_casas.ipynb   # Notebook principal, ya ejecutado (de arriba hacia abajo)
├── app.py                           # App web en Streamlit (estimar precio, barrios y modelo)
├── .streamlit/config.toml           # Colores de la app (verde y blanco)
├── requirements.txt                 # Dependencias
├── README.md                        # Este archivo
├── data/
│   ├── AmesHousing.csv              # Dataset abierto original (82 columnas)
│   ├── ames_complemento.csv         # Barrio + latitud/longitud de cada venta (paquete R AmesHousing/modeldata)
│   └── casas_ames.csv               # Ames convertido al esquema del proyecto (lo genera el notebook)
├── modelo_precio_casas.joblib       # Pipeline completo del mejor modelo (sección 7)
├── metadatos_modelo.json            # Mejor modelo, métricas, rangos y barrios (sección 7)
├── reporte_metricas.csv             # Tabla comparativa (sección 3)
└── mapa_precios.html                # Mapa interactivo con coordenadas reales (sección 6)
```

## Cómo ejecutarlo

```bash
# 1) Entorno virtual limpio
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2) Instalar dependencias
pip install -r requirements.txt

# 3) (Opcional) Volver a ejecutar el notebook completo
jupyter nbconvert --to notebook --execute --inplace prediccion_precios_casas.ipynb

# 4) Lanzar la app web
streamlit run app.py               # -> http://localhost:8501
```

El modelo ya viene exportado. Si la app da un error al cargarlo (porque tu versión de scikit-learn es distinta), vuelve a ejecutar el paso 3 y se regenera.

## La app

`streamlit run app.py` abre la app, con los colores en `.streamlit/config.toml` (verde y blanco, con modo claro y oscuro; se elige en el menú ⋮). Tiene tres pestañas:

- **Estimar precio:** eliges el barrio y las características de la casa; el precio se actualiza al instante y se compara con las ventas reales de ese barrio y su ubicación en el mapa.
- **Barrios:** mapa y tabla de los 28 barrios con su precio mediano, precio por m² y número de ventas.
- **Modelo:** datos usados, modelo elegido, limitaciones y tabla de métricas.

## Conversión de Ames al esquema del proyecto

| Columna | Origen en Ames |
|---|---|
| `area_m2` | `Gr Liv Area` (pies² → m²) |
| `habitaciones` | `Bedroom AbvGr` |
| `banos` | `Full Bath` + 0.5·`Half Bath` + `Bsmt Full Bath` + 0.5·`Bsmt Half Bath` |
| `anio_construccion` | `Year Built` |
| `garaje` | `Garage Cars` > 0 |
| `jardin` | `Wood Deck SF` > 0 (**aproximación**: Ames no tiene columna de jardín) |
| `ubicacion` | `Neighborhood` (28 barrios; los de < 20 casas en train se agrupan) |
| `precio` | `SalePrice` (USD) |

## Limitaciones

- Un solo mercado y época (Ames, 2006–2010): no se puede aplicar tal cual a otra ciudad u otro año.
- `jardin` es una aproximación.
- Solo se usan las 7 características del enunciado; el error es mayor en las casas caras.
- El MAE que muestra la app no es un intervalo de confianza.

## Stack

Python · pandas · scikit-learn · matplotlib · seaborn · Folium · Streamlit · joblib · Jupyter

---

*Los precios son estimaciones estadísticas, no una tasación oficial.*
