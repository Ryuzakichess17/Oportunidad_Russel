import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.neighbors import BallTree

# Configuración inicial de la página
st.set_page_config(page_title="Radar de Oportunidades - LIMA", layout="wide")

# 1. Función para limpiar coordenadas sucias
def clean_coords(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, str):
        val = val.replace("'", "").replace('"', '').strip()
    try:
        return float(val)
    except ValueError:
        return np.nan

# 2. Carga de datos con Caché
@st.cache_data
def load_data():
    # Cargar Ventas
    df_sales = pd.read_excel('data/Consolidado.xlsx')
    
    # Limpiar coordenadas de ventas
    df_sales['LATITUDE'] = df_sales['LATITUDE'].apply(clean_coords)
    df_sales['LONGITUDE'] = df_sales['LONGITUDE'].apply(clean_coords)
    df_sales = df_sales.dropna(subset=['LATITUDE', 'LONGITUDE'])
    
    # Cargar Antenas
    df_antennas = pd.read_excel('data/Consolidado_OnAir_06072026.xlsx')
    df_antennas['Latitud'] = df_antennas['Latitud'].apply(clean_coords)
    df_antennas['Longitud'] = df_antennas['Longitud'].apply(clean_coords)
    df_antennas = df_antennas.dropna(subset=['Latitud', 'Longitud'])
    
    return df_sales, df_antennas

# 3. Procesamiento de distancias con Caché
@st.cache_data
def process_distances(df_sales, df_antennas, radius_km=2.0):
    antennas_rad = np.deg2rad(df_antennas[['Latitud', 'Longitud']].values)
    sales_rad = np.deg2rad(df_sales[['LATITUDE', 'LONGITUDE']].values)
    
    tree = BallTree(antennas_rad, metric='haversine')
    distances, indices = tree.query(sales_rad, k=1)
    
    distances_km = distances.flatten() * 6371
    
    df_sales_assigned = df_sales.copy()
    df_sales_assigned['Nearest_Antenna_Idx'] = indices.flatten()
    df_sales_assigned['Distance_km'] = distances_km
    
    sales_in_range = df_sales_assigned[df_sales_assigned['Distance_km'] <= radius_km]
    sales_count = sales_in_range.groupby('Nearest_Antenna_Idx').size().reset_index(name='Ventas_2km')
    
    df_antennas = df_antennas.copy()
    df_antennas['Ventas_2km'] = 0
    df_antennas.loc[sales_count['Nearest_Antenna_Idx'], 'Ventas_2km'] = sales_count['Ventas_2km'].values
    
    return df_sales_assigned, df_antennas

# --- INTERFAZ DE USUARIO ---
st.title("🎯 Radar de Oportunidades de Ventas - LIMA")

with st.spinner("Cargando y limpiando datos..."):
    sales_raw, antennas_raw = load_data()

with st.spinner("Calculando asignaciones a 2km..."):
    sales_processed, antennas_processed = process_distances(sales_raw, antennas_raw, radius_km=2.0)

# --- FILTROS LATERALES ---
st.sidebar.header("⚙️ Configuración y Filtros")

# 1. Filtro de Distrito
distritos_disponibles = sorted(antennas_processed['Distrito'].dropna().unique())
distrito_seleccionado = st.sidebar.multiselect("📍 Filtrar por Distrito", distritos_disponibles)

# 2. Filtro de UserType
usertypes_disponibles = sorted(sales_processed['USERTYPE'].dropna().unique())
usertype_seleccionado = st.sidebar.multiselect("👤 Filtrar por Tipo de Usuario (USERTYPE)", usertypes_disponibles)

# 3. Filtro de Límite de Oportunidad
max_ventas_op = st.sidebar.slider("⚠️ Límite de ventas para ser 'Oportunidad'", min_value=0, max_value=100, value=0)

# --- APLICAR FILTROS ---
antennas_filtered = antennas_processed.copy()
sales_filtered = sales_processed.copy()

if distrito_seleccionado:
    antennas_filtered = antennas_filtered[antennas_filtered['Distrito'].isin(distrito_seleccionado)]
    sales_filtered = sales_filtered[sales_filtered['DISTRICT'].isin(distrito_seleccionado)]

if usertype_seleccionado:
    sales_filtered = sales_filtered[sales_filtered['USERTYPE'].isin(usertype_seleccionado)]

# Identificar las antenas que cumplen el criterio de oportunidad
antennas_oportunidad = antennas_filtered[antennas_filtered['Ventas_2km'] <= max_ventas_op]

# --- NAVEGADOR DE ANTENAS (ZOOM) ---
st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Explorar Antenas")
lista_antenas = ["🗺️ Ver todo el mapa"] + list(antennas_oportunidad['Nombre de sitio'].unique())
antena_zoom = st.sidebar.selectbox("Selecciona una antena para hacer zoom directo:", lista_antenas)

if antena_zoom != "🗺️ Ver todo el mapa":
    datos_antena = antennas_oportunidad[antennas_oportunidad['Nombre de sitio'] == antena_zoom].iloc[0]
    center_lat = datos_antena['Latitud']
    center_lon = datos_antena['Longitud']
    zoom_level = 15 
else:
    center_lat = antennas_filtered['Latitud'].mean() if not antennas_filtered.empty else -12.0464
    center_lon = antennas_filtered['Longitud'].mean() if not antennas_filtered.empty else -77.0428
    zoom_level = 9 

# --- MÉTRICAS SUPERIORES (AHORA CON 3 COLUMNAS) ---
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="Total Antenas en pantalla", value=len(antennas_filtered))
with col2:
    st.metric(label=f"Antenas de Oportunidad (≤ {max_ventas_op} ventas)", value=len(antennas_oportunidad))
with col3:
    st.metric(label="Total Ventas en pantalla", value=len(sales_filtered))

# --- CONSTRUCCIÓN DEL MAPA ---
antennas_oportunidad_mapa = antennas_oportunidad.copy()
antennas_oportunidad_mapa['Tipo'] = 'Oportunidad (Pocas/Cero ventas)'

antennas_buenas = antennas_filtered[antennas_filtered['Ventas_2km'] > max_ventas_op].copy()
antennas_buenas['Tipo'] = 'Antena Cubierta'

df_mapa_antenas = pd.concat([antennas_oportunidad_mapa, antennas_buenas])

# Figura base: Antenas (Usando #00FF00 para un verde intenso)
fig = px.scatter_mapbox(
    df_mapa_antenas, 
    lat="Latitud", 
    lon="Longitud", 
    color="Tipo",
    color_discrete_map={
        'Oportunidad (Pocas/Cero ventas)': 'red', 
        'Antena Cubierta': '#00FF00'  # Verde claro muy intenso
    },
    hover_name="Nombre de sitio",
    hover_data={"Distrito": True, "Ventas_2km": True, "Latitud": False, "Longitud": False, "Tipo": False},
    zoom=zoom_level,
    center={"lat": center_lat, "lon": center_lon},
    height=600
)

# Forzar el tamaño de los puntos de las antenas para que sean más grandes (tamaño 16)
fig.update_traces(marker=dict(size=10))

# Capa de Ventas: Color por Partner
if not sales_filtered.empty:
    fig_sales = px.scatter_mapbox(
        sales_filtered, 
        lat="LATITUDE", 
        lon="LONGITUDE", 
        color="PARTNER", 
        hover_name="PARTNER",
        hover_data={"DISTRICT": True, "ACTIVATIONTYPE": True, "USERTYPE": True, "LATITUDE": False, "LONGITUDE": False}
    )
    for trace in fig_sales.data:
        # Puntos de ventas más pequeños para que no tapen las antenas
        trace.marker.size = 5 
        fig.add_trace(trace)

fig.update_layout(mapbox_style="open-street-map", margin={"r":0,"t":0,"l":0,"b":0})
st.plotly_chart(fig, use_container_width=True)

# --- TABLA DE DATOS ---
st.markdown("### 📋 Listado de Antenas de Oportunidad")
st.dataframe(antennas_oportunidad[['Nombre de sitio', 'Distrito', 'Ventas_2km', 'Latitud', 'Longitud']].sort_values('Ventas_2km'))