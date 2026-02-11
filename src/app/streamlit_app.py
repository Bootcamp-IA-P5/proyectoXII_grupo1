import streamlit as st
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

# Añadir el directorio raíz al path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.inference.predict import get_model, get_class_names, process_image, process_video
from src.database.db import DetectionDB

# Configuración de la página
st.set_page_config(
    page_title="Detección de Marcas",
    page_icon="🎯",
    layout="wide"
)

# Inicializar modelo y base de datos
@st.cache_resource
def load_model():
    """Carga el modelo YOLO (cached para mejor rendimiento)"""
    try:
        model = get_model("models/best.pt")
        # Mostrar info del modelo en sidebar
        return model
    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}")
        return None

@st.cache_resource
def get_db():
    """Obtiene la instancia de la base de datos"""
    return DetectionDB()

# Cargar recursos
model = load_model()
db = get_db()

# Título principal
st.title("🎯 Sistema de Detección de Marcas")
st.markdown("---")

# Sidebar con opciones
st.sidebar.title("Opciones")

# Mostrar info del modelo
if model is not None:
    class_names = get_class_names(model)
    st.sidebar.success(f"✅ Modelo cargado")
    st.sidebar.info(f"📊 Clases: {', '.join(class_names.values())}")

page = st.sidebar.radio(
    "Navegación",
    ["Subir Imagen", "Subir Video", "Ver Historial", "Estadísticas"]
)

if page == "Subir Imagen":
    st.header("📷 Subir y Analizar Imagen")
    
    uploaded_file = st.file_uploader(
        "Selecciona una imagen",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Sube una imagen para detectar logos de marcas"
    )
    
    if uploaded_file is not None:
        # Mostrar imagen original
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Imagen Original")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        
        if model is not None:
            # Procesar imagen
            with st.spinner("🔍 Analizando imagen..."):
                # Guardar temporalmente
                temp_path = f"temp_{uploaded_file.name}"
                image.save(temp_path)
                
                try:
                    class_names = get_class_names(model)
                    result = process_image(model, temp_path, class_names=class_names)
                    
                    # Mostrar resultados
                    with col2:
                        st.subheader("Imagen con Detecciones")
                        if result["annotated_image"] is not None:
                            # Convertir BGR a RGB para mostrar
                            annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
                            st.image(annotated_rgb, use_container_width=True)
                        else:
                            st.info("No se encontraron detecciones")
                    
                    # Mostrar información de detecciones
                    st.markdown("---")
                    st.subheader("📊 Resultados de la Detección")
                    
                    if result["num_detections"] > 0:
                        st.success(f"✅ Se encontraron {result['num_detections']} detección(es)")
                        
                        # Mostrar cada detección
                        for i, det in enumerate(result["detections"], 1):
                            with st.expander(f"Detección {i}: {det['class_name']} - {det['confidence']:.2%}"):
                                col_a, col_b = st.columns(2)
                                
                                with col_a:
                                    st.write("**Información:**")
                                    st.write(f"- Clase: {det['class_name']}")
                                    st.write(f"- Confianza: {det['confidence']:.2%}")
                                    st.write(f"- Bounding Box: {det['bbox']}")
                                
                                with col_b:
                                    if det.get("cropped_image") is not None:
                                        st.write("**Imagen Recortada:**")
                                        cropped_rgb = cv2.cvtColor(det["cropped_image"], cv2.COLOR_BGR2RGB)
                                        st.image(cropped_rgb, use_container_width=True)
                        
                        # Botón para guardar en base de datos
                        if st.button("💾 Guardar en Base de Datos"):
                            analysis_id = db.save_detection(
                                uploaded_file.name,
                                "image",
                                result
                            )
                            st.success(f"✅ Guardado en base de datos (ID: {analysis_id})")
                            st.balloons()
                    else:
                        st.warning("⚠️ No se detectaron marcas en la imagen")
                    
                    # Limpiar archivo temporal
                    Path(temp_path).unlink()
                    
                except Exception as e:
                    st.error(f"Error al procesar la imagen: {e}")
                    if Path(temp_path).exists():
                        Path(temp_path).unlink()
        else:
            st.error("❌ El modelo no está disponible. Verifica que el archivo models/best.pt existe.")

elif page == "Subir Video":
    st.header("🎥 Subir y Analizar Video")
    
    uploaded_file = st.file_uploader(
        "Selecciona un video",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Sube un video para detectar logos de marcas"
    )
    
    if uploaded_file is not None:
        # Guardar video temporalmente
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Mostrar video original
        st.subheader("Video Original")
        st.video(temp_path)
        
        if model is not None:
            if st.button("▶️ Iniciar Análisis"):
                with st.spinner("🔄 Procesando video... Esto puede tardar unos minutos."):
                    try:
                        class_names = get_class_names(model)
                        # Procesar video
                        output_path = f"output_{uploaded_file.name}"
                        stats = process_video(model, temp_path, output_path=output_path, class_names=class_names)
                        
                        st.success("✅ Procesamiento completado")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("Video con Detecciones")
                            # Convertir a formato compatible con navegador si es necesario (generalmente mp4 h264 funciona)
                            # Nota: OpenCV puede generar archivos que no se reproducen en todos los navegadores.
                            # Streamlit recomienda mp4 con codec H.264.
                            st.video(output_path)
                            
                        with col2:
                            st.subheader("📊 Estadísticas del Video")
                            st.metric("Total Frames", stats["total_frames"])
                            st.metric("Frames con Detección", stats["frames_with_detection"])
                            st.metric("Tiempo Total (s)", f"{stats['total_time_seconds']:.2f}")
                            st.metric("Porcentaje Detección", f"{stats['percentage']:.2f}%")
                        
                        # Botón para guardar en base de datos
                        if st.button("💾 Guardar Estadísticas"):
                            # Adaptar el resultado para guardar en DB
                            # La DB espera 'num_detections' y 'detections' (lista)
                            # Para video, guardaremos el resumen en metadata y num_detections como total_detections
                            
                            # Crear un objeto de resultado compatible con save_detection
                            video_result = {
                                "num_detections": stats["total_detections"],
                                "image_path": output_path, # Usamos path del video
                                "detections": [] # No guardamos cada detección individual por frame en la tabla principal para evitar explosión de datos
                            }
                            
                            analysis_id = db.save_detection(
                                uploaded_file.name,
                                "video",
                                video_result
                            )
                            st.success(f"✅ Estadísticas guardadas en base de datos (ID: {analysis_id})")
                            
                    except Exception as e:
                        st.error(f"Error al procesar el video: {e}")
                    finally:
                        # Limpiar archivos temporales (opcional, cuidado con borrar el output si se quiere descargar)
                        if Path(temp_path).exists():
                            Path(temp_path).unlink()
                            
        else:
            st.error("❌ El modelo no está disponible.")

elif page == "Ver Historial":
    st.header("📚 Historial de Análisis")
    
    analyses = db.get_all_analyses()
    
    if analyses:
        st.write(f"Total de análisis: {len(analyses)}")
        
        for analysis in analyses:
            with st.expander(
                f"📄 {analysis['filename']} - "
                f"{analysis['num_detections']} detección(es) - "
                f"{analysis['created_at']}"
            ):
                st.write(f"**Tipo:** {analysis['file_type']}")
                st.write(f"**Fecha:** {analysis['created_at']}")
                
                detections = db.get_detections_by_analysis(analysis['id'])
                
                if detections:
                    st.write("**Detecciones:**")
                    for det in detections:
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.write(f"- {det['class_name']}: {det['confidence']:.2%}")
                        with col2:
                            if det.get('cropped_image_path') and Path(det['cropped_image_path']).exists():
                                cropped_img = cv2.imread(det['cropped_image_path'])
                                cropped_rgb = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
                                st.image(cropped_rgb, width=100)
    else:
        st.info("No hay análisis guardados aún. Sube una imagen para comenzar.")

elif page == "Estadísticas":
    st.header("📊 Estadísticas Generales")
    
    stats = db.get_statistics()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total de Análisis", stats["total_analyses"])
    
    with col2:
        st.metric("Total de Detecciones", stats["total_detections"])
    
    if stats["detections_by_class"]:
        st.subheader("Detecciones por Marca")
        
        for class_stat in stats["detections_by_class"]:
            st.write(f"**{class_stat['class_name']}**")
            st.write(f"- Total: {class_stat['count']}")
            st.write(f"- Confianza promedio: {class_stat['avg_confidence']:.2%}")
            st.progress(float(class_stat['avg_confidence']))
            st.markdown("---")

