import streamlit as st
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Añadir el directorio raíz al path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.inference.predict import get_model, get_class_names, process_image, process_video
from src.database.db import DetectionDB
from src.inference.analytics import (
    generate_heatmap, overlay_heatmap, extract_dominant_colors,
    create_color_palette_image, analyze_logo_size, get_brand_colors,
    analyze_color_similarity, rgb_to_hex, get_color_name
)

# Configuración de la página
st.set_page_config(
    page_title="Brand Detection System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado para mejorar el diseño
st.markdown("""
<style>
    /* Mejorar el header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        margin: 0;
        font-weight: 700;
    }
    
    .main-header p {
        color: #f0f0f0;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* Mejorar las métricas */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }
    
    /* Mejorar los botones */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Mejorar los expanders */
    .streamlit-expanderHeader {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        font-weight: 600;
    }
    
    /* Cards personalizadas */
    .custom-card {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# Header principal
st.markdown("""
<div class="main-header">
    <h1>🎯 Brand Detection System</h1>
    <p>Detección inteligente de marcas en imágenes y videos</p>
</div>
""", unsafe_allow_html=True)

# Inicializar modelo y base de datos
@st.cache_resource
def load_model():
    """Carga el modelo YOLO (cached para mejor rendimiento)"""
    try:
        model = get_model("models/best.pt")
        return model
    except Exception as e:
        st.error(f"❌ Error al cargar el modelo: {e}")
        return None

@st.cache_resource
def get_db():
    """Obtiene la instancia de la base de datos"""
    return DetectionDB()

# Cargar recursos
model = load_model()
db = get_db()

# Sidebar con opciones
with st.sidebar:
    st.markdown("### ⚙️ Panel de Control")
    
    # Mostrar info del modelo
    if model is not None:
        class_names = get_class_names(model)
        st.success("✅ Modelo cargado correctamente")
        
        with st.expander("📊 Información del Modelo", expanded=True):
            st.markdown(f"**Clases detectables:**")
            for idx, name in class_names.items():
                st.markdown(f"- 🏷️ {name.capitalize()}")
    else:
        st.error("❌ Modelo no disponible")
    
    st.markdown("---")
    
    # Navegación
    st.markdown("### 🧭 Navegación")
    page = st.radio(
        "Selecciona una opción:",
        ["📷 Subir Imagen", "🎥 Subir Video", "📚 Ver Historial", "📊 Estadísticas"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # Info adicional
    with st.expander("ℹ️ Información"):
        st.markdown("""
        **Sistema de Detección de Marcas**
        
        - Detección en tiempo real
        - Análisis de videos
        - Estadísticas detalladas
        - Almacenamiento en BD
        """)

# Contenido principal
if page == "📷 Subir Imagen":
    st.markdown("## 📷 Análisis de Imagen")
    st.markdown("Sube una imagen para detectar logos de marcas")
    
    uploaded_file = st.file_uploader(
        "Arrastra o selecciona una imagen",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Formatos soportados: JPG, PNG, BMP"
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2, gap="large")
        
        with col1:
            st.markdown("### 🖼️ Imagen Original")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        
        if model is not None:
            with st.spinner("🔍 Analizando imagen..."):
                temp_path = f"temp_{uploaded_file.name}"
                image.save(temp_path)
                
                try:
                    class_names = get_class_names(model)
                    result = process_image(model, temp_path, class_names=class_names)
                    
                    with col2:
                        st.markdown("### 🎯 Imagen con Detecciones")
                        if result["annotated_image"] is not None:
                            annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
                            st.image(annotated_rgb, use_container_width=True)
                        else:
                            st.info("ℹ️ No se encontraron detecciones")
                    
                    # Resultados
                    st.markdown("---")
                    st.markdown("## 📊 Resultados del Análisis")
                    
                    if result["num_detections"] > 0:
                        # Métricas principales
                        metric_cols = st.columns(3)
                        with metric_cols[0]:
                            st.metric("🎯 Detecciones", result['num_detections'])
                        with metric_cols[1]:
                            avg_conf = np.mean([d['confidence'] for d in result['detections']])
                            st.metric("📈 Confianza Media", f"{avg_conf:.1%}")
                        with metric_cols[2]:
                            unique_brands = len(set(d['class_name'] for d in result['detections']))
                            st.metric("🏷️ Marcas Únicas", unique_brands)
                        
                        st.markdown("---")
                        
                        # Detalles de cada detección
                        st.markdown("### 🔍 Detalles de Detecciones")
                        for i, det in enumerate(result["detections"], 1):
                            with st.expander(f"🎯 Detección {i}: {det['class_name'].upper()} - {det['confidence']:.1%}", expanded=i==1):
                                det_col1, det_col2 = st.columns([2, 1])
                                
                                with det_col1:
                                    st.markdown("**📋 Información:**")
                                    st.markdown(f"- **Marca:** {det['class_name'].capitalize()}")
                                    st.markdown(f"- **Confianza:** {det['confidence']:.2%}")
                                    st.markdown(f"- **Coordenadas:** {det['bbox']}")
                                    
                                    # Progress bar de confianza
                                    st.progress(det['confidence'])
                                
                                with det_col2:
                                    if det.get("cropped_image") is not None:
                                        st.markdown("**🖼️ Recorte:**")
                                        cropped_rgb = cv2.cvtColor(det["cropped_image"], cv2.COLOR_BGR2RGB)
                                        st.image(cropped_rgb, use_container_width=True)
                        
                        # Botón para guardar
                        st.markdown("---")
                        if st.button("💾 Guardar en Base de Datos", type="primary", use_container_width=True):
                            analysis_id = db.save_detection(
                                uploaded_file.name,
                                "image",
                                result
                            )
                            st.success(f"✅ Guardado exitosamente (ID: {analysis_id})")
                            st.balloons()

                        # --- ANÁLISIS AVANZADO ---
                        st.markdown("---")
                        st.markdown("## 🔬 Análisis Avanzado de Computer Vision")
                        
                        # Leer imagen original para analytics
                        original_cv_image = cv2.imread(temp_path)
                        
                        # Tabs para diferentes análisis
                        tab_heat, tab_color, tab_size = st.tabs(["🔥 Heatmap de Atención", "🎨 Análisis de Color", "📏 Análisis de Tamaño"])
                        
                        # 1. HEATMAP
                        with tab_heat:
                            st.markdown("### 🔥 Zonas de Mayor Atención")
                            st.markdown("Mapa de calor basado en la confianza de las detecciones.")
                            
                            heatmap = generate_heatmap(result['detections'], original_cv_image.shape)
                            overlay = overlay_heatmap(original_cv_image, heatmap, alpha=0.6)
                            
                            hm_col1, hm_col2 = st.columns(2)
                            with hm_col1:
                                st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Heatmap Overlay", use_container_width=True)
                            with hm_col2:
                                st.image(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), caption="Heatmap Puro (Jet Colormap)", use_container_width=True)

                        # 2. ANÁLISIS DE COLOR
                        with tab_color:
                            st.markdown("### 🎨 Paleta de Colores por Marca")
                            st.markdown("Colores dominantes extraídos de cada logo detectado.")
                            
                            brand_colors_ref = get_brand_colors()
                            
                            for i, det in enumerate(result['detections']):
                                if det.get("cropped_image") is not None:
                                    with st.container():
                                        st.markdown(f"#### 🏷️ Detección {i+1}: {det['class_name'].upper()}")
                                        c_col1, c_col2 = st.columns([1, 3])
                                        
                                        # Imagen del logo
                                        with c_col1:
                                            st.image(cv2.cvtColor(det["cropped_image"], cv2.COLOR_BGR2RGB), width=150)
                                        
                                        # Análisis de colores
                                        with c_col2:
                                            # Extraer colores
                                            dominant_colors = extract_dominant_colors(det["cropped_image"], n_colors=5)
                                            palette_img = create_color_palette_image(dominant_colors, width=500, height=50)
                                            st.image(cv2.cvtColor(palette_img, cv2.COLOR_BGR2RGB), caption="Paleta de Colores Dominantes")
                                            
                                            # Mostrar códigos Hex y Nombres
                                            cols_hex = st.columns(5)
                                            for idx, color in enumerate(dominant_colors):
                                                hex_code = rgb_to_hex(color)
                                                color_name = get_color_name(color)
                                                with cols_hex[idx]:
                                                    st.color_picker(f"{color_name}", hex_code, key=f"cp_{i}_{idx}", disabled=True)
                                            
                                            # Similitud con marca (si existe referencia)
                                            if det['class_name'].lower() in brand_colors_ref:
                                                sim_score = analyze_color_similarity(dominant_colors, brand_colors_ref)
                                                score = sim_score.get(det['class_name'].lower(), 0)
                                                st.progress(score, text=f"🔍 Coincidencia con identidad visual corporativa: {score:.1%}")
                                            else:
                                                st.info(f"ℹ️ No hay referencia de colores corporativos para '{det['class_name']}'")
                                    st.divider()

                        # 3. ANÁLISIS DE TAMAÑO
                        with tab_size:
                            st.markdown("### 📏 Prominencia de Marca en Pantalla")
                            
                            for i, det in enumerate(result['detections']):
                                size_analysis = analyze_logo_size(det['bbox'], original_cv_image.shape)
                                
                                with st.container():
                                    st.markdown(f"#### 🏷️ Detección {i+1}: {det['class_name'].upper()}")
                                    
                                    sz_col1, sz_col2, sz_col3 = st.columns(3)
                                    with sz_col1:
                                        st.metric("Ocupación en Pantalla", f"{size_analysis['percentage_of_frame']:.2f}%")
                                    with sz_col2:
                                        st.metric("Categoría de Tamaño", size_analysis['size_category'])
                                    with sz_col3:
                                        st.metric("Prominencia Visual", size_analysis['prominence'])
                                    
                                    # Gráfico de gauge simple para tamaño
                                    st.progress(min(size_analysis['percentage_of_frame'] / 50, 1.0), text=f"Impacto Visual: {size_analysis['percentage_of_frame']:.1f}% del frame")
                                st.divider()
                    else:
                        st.warning("⚠️ No se detectaron marcas en la imagen")
                    
                    Path(temp_path).unlink()
                    
                except Exception as e:
                    st.error(f"❌ Error al procesar: {e}")
                    if Path(temp_path).exists():
                        Path(temp_path).unlink()
        else:
            st.error("❌ Modelo no disponible")

elif page == "🎥 Subir Video":
    st.markdown("## 🎥 Análisis de Video")
    st.markdown("Sube un video para detectar logos de marcas frame por frame")
    
    uploaded_file = st.file_uploader(
        "Arrastra o selecciona un video",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Formatos soportados: MP4, AVI, MOV, MKV"
    )
    
    if uploaded_file is not None:
        st.markdown("### 📹 Video Original")
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.video(temp_path)
        
        if model is not None:
            if st.button("▶️ Iniciar Análisis", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                with st.spinner("🔄 Procesando video... Esto puede tardar varios minutos."):
                    try:
                        class_names = get_class_names(model)
                        output_path = f"output_{uploaded_file.name}"
                        stats = process_video(model, temp_path, output_path=output_path, class_names=class_names)
                        
                        progress_bar.progress(100)
                        status_text.success("✅ Procesamiento completado")
                        
                        st.markdown("---")
                        
                        col1, col2 = st.columns(2, gap="large")
                        
                        with col1:
                            st.markdown("### 🎬 Video Procesado")
                            st.video(output_path)
                        
                        with col2:
                            st.markdown("### 📊 Estadísticas del Análisis")
                            
                            # Métricas
                            st.metric("🎞️ Total Frames", f"{stats['total_frames']:,}")
                            st.metric("🎯 Frames con Detección", f"{stats['frames_with_detection']:,}")
                            st.metric("⏱️ Tiempo Total", f"{stats['total_time_seconds']:.2f}s")
                            st.metric("📈 Porcentaje Detección", f"{stats['percentage']:.1f}%")
                            
                            # Gráfico de porcentaje
                            fig = go.Figure(go.Indicator(
                                mode = "gauge+number+delta",
                                value = stats['percentage'],
                                title = {'text': "Exposición de Marca"},
                                delta = {'reference': 50},
                                gauge = {
                                    'axis': {'range': [None, 100]},
                                    'bar': {'color': "#667eea"},
                                    'steps': [
                                        {'range': [0, 33], 'color': "lightgray"},
                                        {'range': [33, 66], 'color': "gray"},
                                        {'range': [66, 100], 'color': "darkgray"}
                                    ],
                                    'threshold': {
                                        'line': {'color': "red", 'width': 4},
                                        'thickness': 0.75,
                                        'value': 90
                                    }
                                }
                            ))
                            fig.update_layout(height=300)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Guardar estadísticas
                        st.markdown("---")
                        if st.button("💾 Guardar Estadísticas", type="primary", use_container_width=True):
                            video_result = {
                                "num_detections": stats["total_detections"],
                                "image_path": output_path,
                                "detections": []
                            }
                            
                            analysis_id = db.save_detection(
                                uploaded_file.name,
                                "video",
                                video_result
                            )
                            st.success(f"✅ Estadísticas guardadas (ID: {analysis_id})")

                        # --- ANÁLISIS DETALLADO (NUEVO) ---
                        if stats.get("detailed_detections"):
                            st.markdown("---")
                            st.markdown("## 📈 Análisis Detallado Frame a Frame")
                            
                            # Convertir a DataFrame
                            df = pd.DataFrame(stats["detailed_detections"])
                            
                            if not df.empty:
                                d_col1, d_col2 = st.columns([2, 1])
                                
                                with d_col1:
                                    st.subheader("📊 Trayectoria 3D Espacio-Tiempo")
                                    st.markdown("Visualiza cómo se mueven los logos en el tiempo.")
                                    
                                    # Gráfico 3D de trayectorias
                                    fig_3d = px.scatter_3d(
                                        df, 
                                        x='center_x', 
                                        y='center_y', 
                                        z='time_sec',
                                        color='class_name',
                                        size='confidence',
                                        hover_data=['track_id', 'quality_label'],
                                        title='Trayectoria de Logos (X, Y, Tiempo)',
                                        labels={'center_x': 'Posición X', 'center_y': 'Posición Y', 'time_sec': 'Tiempo (s)'}
                                    )
                                    # Invertir eje Y para que coincida con coordenadas de imagen (origen arriba-izq)
                                    fig_3d.update_scenes(yaxis_autorange="reversed")
                                    st.plotly_chart(fig_3d, use_container_width=True)
                                
                                with d_col2:
                                    st.subheader("💎 Calidad de Detección")
                                    
                                    # KPIs de calidad
                                    high_quality = len(df[df['quality_label'] == 'Alta'])
                                    total_dets = len(df)
                                    quality_ratio = high_quality / total_dets if total_dets > 0 else 0
                                    
                                    st.metric("💎 Índice de Alta Calidad", f"{quality_ratio:.1%}", 
                                              help="Porcentaje de detecciones con alta confianza y buen tamaño.")
                                    
                                    st.markdown("#### Distribución de Calidad")
                                    quality_counts = df['quality_label'].value_counts()
                                    fig_quality = px.pie(
                                        names=quality_counts.index, 
                                        values=quality_counts.values,
                                        color=quality_counts.index,
                                        color_discrete_map={'Alta': '#00CC96', 'Media': '#AB63FA', 'Baja': '#EF553B'},
                                        hole=0.4
                                    )
                                    fig_quality.update_layout(height=250, margin=dict(t=0, b=0, l=0, r=0))
                                    st.plotly_chart(fig_quality, use_container_width=True)

                            # Tabla de datos y Exportación
                            st.markdown("### 📥 Exportar Datos")
                            
                            # Preprocesar DF para display (remover columnas complejas)
                            df['center_x'] = df['center'].apply(lambda x: x[0])
                            df['center_y'] = df['center'].apply(lambda x: x[1])
                            display_df = df.drop(columns=['bbox', 'center'])
                            
                            st.dataframe(display_df.head(100), use_container_width=True, height=200)
                            
                            # Botones de descarga
                            csv = display_df.to_csv(index=False).encode('utf-8')
                            
                            st.download_button(
                                "📥 Descargar reporte completo (CSV)",
                                csv,
                                "reporte_detecciones.csv",
                                "text/csv",
                                key='download-csv'
                            )

                            
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
                    finally:
                        if Path(temp_path).exists():
                            Path(temp_path).unlink()
        else:
            st.error("❌ Modelo no disponible")

elif page == "📚 Ver Historial":
    st.markdown("## 📚 Historial de Análisis")
    
    analyses = db.get_all_analyses()
    
    if analyses:
        st.info(f"📊 Total de análisis realizados: **{len(analyses)}**")
        
        # Filtros
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            filter_type = st.selectbox("Filtrar por tipo:", ["Todos", "image", "video"])
        
        # Aplicar filtro
        if filter_type != "Todos":
            analyses = [a for a in analyses if a['file_type'] == filter_type]
        
        st.markdown("---")
        
        for analysis in analyses:
            with st.expander(
                f"{'📷' if analysis['file_type'] == 'image' else '🎥'} {analysis['filename']} - "
                f"{analysis['num_detections']} detección(es) - "
                f"{analysis['created_at']}"
            ):
                info_col1, info_col2 = st.columns(2)
                
                with info_col1:
                    st.markdown(f"**Tipo:** {analysis['file_type'].upper()}")
                    st.markdown(f"**Fecha:** {analysis['created_at']}")
                    st.markdown(f"**Detecciones:** {analysis['num_detections']}")
                
                detections = db.get_detections_by_analysis(analysis['id'])
                
                if detections:
                    with info_col2:
                        st.markdown("**Marcas detectadas:**")
                        for det in detections:
                            st.markdown(f"- {det['class_name'].capitalize()}: {det['confidence']:.1%}")
                    
                    st.markdown("---")
                    st.markdown("**🖼️ Imágenes Recortadas:**")
                    
                    img_cols = st.columns(min(len(detections), 4))
                    for idx, det in enumerate(detections):
                        with img_cols[idx % 4]:
                            if det.get('cropped_image_path') and Path(det['cropped_image_path']).exists():
                                cropped_img = cv2.imread(det['cropped_image_path'])
                                cropped_rgb = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
                                st.image(cropped_rgb, caption=f"{det['class_name']} ({det['confidence']:.0%})", use_container_width=True)
    else:
        st.info("ℹ️ No hay análisis guardados. Sube una imagen o video para comenzar.")

elif page == "📊 Estadísticas":
    st.markdown("## 📊 Estadísticas Generales")
    
    stats = db.get_statistics()
    
    # Métricas principales
    metric_cols = st.columns(2)
    with metric_cols[0]:
        st.metric("📁 Total de Análisis", stats["total_analyses"])
    with metric_cols[1]:
        st.metric("🎯 Total de Detecciones", stats["total_detections"])
    
    if stats["detections_by_class"]:
        st.markdown("---")
        st.markdown("### 📈 Detecciones por Marca")
        
        # Gráfico de barras
        brands = [s['class_name'].capitalize() for s in stats["detections_by_class"]]
        counts = [s['count'] for s in stats["detections_by_class"]]
        confidences = [s['avg_confidence'] * 100 for s in stats["detections_by_class"]]
        
        fig = go.Figure(data=[
            go.Bar(name='Cantidad', x=brands, y=counts, marker_color='#667eea'),
            go.Bar(name='Confianza Promedio (%)', x=brands, y=confidences, marker_color='#764ba2')
        ])
        fig.update_layout(
            barmode='group',
            title="Comparativa de Detecciones",
            xaxis_title="Marca",
            yaxis_title="Valor",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Detalles por marca
        st.markdown("---")
        for class_stat in stats["detections_by_class"]:
            with st.expander(f"🏷️ {class_stat['class_name'].upper()}", expanded=True):
                detail_col1, detail_col2 = st.columns(2)
                
                with detail_col1:
                    st.metric("Total Detecciones", class_stat['count'])
                
                with detail_col2:
                    st.metric("Confianza Promedio", f"{class_stat['avg_confidence']:.1%}")
                
                st.progress(float(class_stat['avg_confidence']))
    else:
        st.info("ℹ️ No hay estadísticas disponibles aún.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; padding: 2rem 0;'>
    <p>🎯 Brand Detection System | Powered by YOLOv8 & Streamlit</p>
</div>
""", unsafe_allow_html=True)
