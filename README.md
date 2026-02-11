# 🎯 Brand Detection System - Proyecto XII

Sistema de detección de marcas en imágenes y videos utilizando YOLOv8, diseñado para empresas de publicidad que necesitan medir el tiempo de exposición de logos en contenido multimedia.

## 📋 Descripción del Proyecto

Este proyecto implementa un sistema completo de visión por computador capaz de:
- Detectar logos de marcas en imágenes y videos
- Calcular el tiempo de exposición de cada marca
- Generar informes detallados con estadísticas
- Almacenar resultados en base de datos SQLite
- Proporcionar una interfaz web intuitiva para análisis

### 🎨 Marcas Detectadas

El modelo actual está entrenado para detectar:
- **Coca-Cola**
- **Pepsi**

El sistema está diseñado para ser fácilmente extensible a nuevas marcas.

## 🏗️ Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                     FRONTEND (Streamlit)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Subir Imagen │  │ Subir Video  │  │  Historial   │      │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘      │
└─────────┼──────────────────┼──────────────────┼─────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────┐
│                    INFERENCE ENGINE                          │
│  ┌────────────────────────────────────────────────────────┐ │
│  │              YOLOv8 Detection Model                    │ │
│  │  • process_image() - Detección en imágenes            │ │
│  │  • process_video() - Detección frame-by-frame         │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────┬───────────────────────────────────┘
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
┌──────────────────────┐        ┌──────────────────────┐
│   DETECTION RESULTS  │        │   DATABASE (SQLite)  │
│  • Bounding boxes    │───────▶│  • analyses          │
│  • Confidence scores │        │  • detections        │
│  • Cropped images    │        │  • cropped_images    │
│  • Statistics        │        │  • metadata          │
└──────────────────────┘        └──────────────────────┘
```

## 📂 Estructura del Proyecto

```
proyectoXII_grupo1/
├── README.md                    # Documentación principal
├── requirements.txt             # Dependencias Python
├── Dockerfile                   # Configuración Docker
├── docker-compose.yml           # Orquestación de servicios
│
├── scripts/                     # Scripts auxiliares
│   ├── download_dataset.py      # Descarga datasets de Roboflow
│   └── run_app.sh               # Script de inicio rápido
│
├── src/                         # Código fuente principal
│   ├── app/
│   │   └── streamlit_app.py     # Interfaz web (Streamlit)
│   ├── inference/
│   │   └── predict.py           # Lógica de detección (YOLO)
│   ├── database/
│   │   └── db.py                # Gestión de base de datos
│   └── training/
│       └── train.py             # Script de entrenamiento
│
├── models/                      # Modelos entrenados
│   ├── best.pt                  # Modelo multi-marca actual
│   └── pretrained/              # Modelos base de YOLO
│       ├── yolov8n.pt
│       └── yolo26n.pt
│
├── data/                        # Datasets de entrenamiento
│   └── detections.db            # Base de datos SQLite
│
└── tests/                       # Tests y archivos de prueba
```

## 🚀 Instalación y Configuración

### Requisitos Previos

- Python 3.11+
- pip
- (Opcional) Docker y Docker Compose

### Opción 1: Instalación Local

1. **Clonar el repositorio**
```bash
git clone <repository-url>
cd proyectoXII_grupo1
```

2. **Crear entorno virtual**
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. **Instalar dependencias**
```bash
pip install -r requirements.txt
```

4. **Configurar variables de entorno** (opcional, solo para descargar datasets)
```bash
# Crear archivo .env
echo "ROBOFLOW_API_KEY=tu_api_key_aqui" > .env
```

### Opción 2: Docker

```bash
docker-compose up --build
```

La aplicación estará disponible en `http://localhost:8501`

## 💻 Uso del Sistema

### 1. Ejecutar la Aplicación Web

```bash
streamlit run src/app/streamlit_app.py
```

La interfaz se abrirá automáticamente en `http://localhost:8501`

### 2. Funcionalidades Disponibles

#### 📷 Subir Imagen
1. Selecciona "Subir Imagen" en el menú lateral
2. Carga una imagen (JPG, PNG, BMP)
3. Visualiza las detecciones con bounding boxes
4. **🔬 Análisis Avanzado de Computer Vision**:
   - **🔥 Heatmap**: Visualiza las zonas de mayor atención/confianza
   - **🎨 Análisis de Color**: Paleta de colores dominantes y coincidencia con branding
   - **📏 Análisis de Tamaño**: Métricas de prominencia y ocupación en pantalla
5. Guarda los resultados en la base de datos

#### 🎥 Subir Video
1. Selecciona "Subir Video" en el menú lateral
2. Carga un video (MP4, AVI, MOV, MKV)
3. Inicia el análisis (puede tardar varios minutos)
4. Visualiza el video procesado con detecciones
5. Revisa estadísticas:
   - Total de frames analizados
   - Frames con detecciones
   - Tiempo total de exposición
   - Porcentaje de aparición

#### 📊 Ver Historial
- Consulta todos los análisis realizados
- Visualiza imágenes recortadas de detecciones
- Filtra por fecha y tipo de archivo

#### 📈 Estadísticas
- Total de análisis realizados
- Total de detecciones por marca
- Confianza promedio por clase

## 🎓 Entrenar Nuevo Modelo

### 1. Descargar Dataset

```bash
# Configurar API key de Roboflow en .env
python scripts/download_dataset.py
```

### 2. Entrenar Modelo

```bash
python src/training/train.py
```

**Parámetros configurables** (en `src/training/train.py`):
- `epochs`: Número de épocas (default: 50)
- `imgsz`: Tamaño de imagen (default: 640)
- `batch`: Tamaño de batch (default: 8)
- `device`: 'cpu' o 0 para GPU

### 3. Usar Nuevo Modelo

El script de entrenamiento copia automáticamente el mejor modelo a `models/best.pt`. Simplemente reinicia la aplicación Streamlit.

## 🗄️ Base de Datos

El sistema utiliza SQLite con el siguiente esquema:

### Tabla: `analyses`
| Campo | Tipo | Descripción |
|-------|------|-------------|
| id | INTEGER | ID único del análisis |
| filename | TEXT | Nombre del archivo procesado |
| file_type | TEXT | 'image' o 'video' |
| num_detections | INTEGER | Número total de detecciones |
| created_at | TIMESTAMP | Fecha de creación |
| metadata | TEXT | JSON con información adicional |

### Tabla: `detections`
| Campo | Tipo | Descripción |
|-------|------|-------------|
| id | INTEGER | ID único de la detección |
| analysis_id | INTEGER | FK a analyses |
| class_name | TEXT | Nombre de la marca detectada |
| class_id | INTEGER | ID de la clase |
| confidence | REAL | Nivel de confianza (0-1) |
| bbox_x1, bbox_y1, bbox_x2, bbox_y2 | INTEGER | Coordenadas del bounding box |
| cropped_image_path | TEXT | Ruta a imagen recortada |
| created_at | TIMESTAMP | Fecha de detección |

## 🛠️ Tecnologías Utilizadas

### Backend
- **Python 3.11**: Lenguaje principal
- **Ultralytics YOLOv8**: Modelo de detección de objetos
- **PyTorch**: Framework de deep learning
- **OpenCV**: Procesamiento de imágenes y videos
- **SQLite**: Base de datos

### Frontend
- **Streamlit**: Framework para aplicaciones web interactivas
- **Pillow**: Manipulación de imágenes

### DevOps
- **Docker**: Containerización
- **Git**: Control de versiones

## 📊 Métricas del Modelo

El modelo actual (multi-marca: Coca-Cola + Pepsi) ha sido entrenado con:
- **Dataset**: Pepsi-and-CocaCola-Images (Roboflow Universe)
- **Arquitectura**: YOLOv8n (nano)
- **Épocas**: 50 (con early stopping)
- **Clases**: 2 (coke, pepsi)

## 🔧 Configuración Avanzada

### Ajustar Umbral de Confianza

Edita `src/inference/predict.py`:
```python
results = model(image_path, conf=0.5)  # Cambiar 0.5 al umbral deseado
```

### Cambiar Codec de Video

Edita `src/inference/predict.py`:
```python
fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Cambiar codec aquí
```

## 🐛 Solución de Problemas

### Error: "Model not found"
- Verifica que `models/best.pt` existe
- Si no, entrena un modelo o descarga uno preentrenado

### Error: "ROBOFLOW_API_KEY not found"
- Crea un archivo `.env` con tu API key de Roboflow
- Obtén tu key en: https://app.roboflow.com/

### Video no se reproduce en navegador
- El codec `avc1` (H.264) es el más compatible
- Alternativamente, usa `mp4v` pero puede no funcionar en todos los navegadores

### Entrenamiento muy lento
- Usa GPU si está disponible: cambia `device='cpu'` a `device=0`
- Reduce el tamaño de batch si te quedas sin memoria
- Reduce el número de épocas para pruebas rápidas

## 📝 Notas de Desarrollo

### Contribuciones
Las contribuciones son bienvenidas. Por favor:
1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📄 Licencia

Este proyecto es parte de un bootcamp de IA y está disponible para fines educativos.


---

**🎉 ¡Gracias por usar nuestro sistema de detección de marcas!**