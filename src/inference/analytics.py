"""
Módulo de análisis avanzado para detecciones de marcas
Incluye: Heatmaps, análisis de color, y análisis de tamaño
"""
import cv2
import numpy as np
from sklearn.cluster import KMeans
from typing import List, Dict, Tuple
import colorsys

def generate_heatmap(detections: List[Dict], image_shape: Tuple[int, int, int], 
                     overlay_alpha: float = 0.6) -> np.ndarray:
    """
    Genera un mapa de calor mostrando dónde se detectaron logos
    
    Args:
        detections: Lista de detecciones con bbox y confidence
        image_shape: Shape de la imagen original (height, width, channels)
        overlay_alpha: Transparencia del overlay (0-1)
    
    Returns:
        Imagen con heatmap aplicado
    """
    # Crear mapa de calor vacío
    heatmap = np.zeros(image_shape[:2], dtype=np.float32)
    
    # Acumular detecciones ponderadas por confianza
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        confidence = det['confidence']
        
        # Asegurar que las coordenadas estén dentro de la imagen
        x1 = max(0, min(x1, image_shape[1]))
        x2 = max(0, min(x2, image_shape[1]))
        y1 = max(0, min(y1, image_shape[0]))
        y2 = max(0, min(y2, image_shape[0]))
        
        # Añadir peso basado en confianza
        heatmap[y1:y2, x1:x2] += confidence
    
    # Normalizar a rango 0-255
    if heatmap.max() > 0:
        heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    
    # Aplicar blur para suavizar
    heatmap = cv2.GaussianBlur(heatmap, (21, 21), 0)
    
    # Convertir a colormap
    heatmap_colored = cv2.applyColorMap(heatmap.astype(np.uint8), cv2.COLORMAP_JET)
    
    return heatmap_colored


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """
    Superpone el heatmap sobre la imagen original
    
    Args:
        image: Imagen original (BGR)
        heatmap: Heatmap generado (BGR)
        alpha: Transparencia del heatmap (0-1)
    
    Returns:
        Imagen con heatmap superpuesto
    """
    # Asegurar que ambas imágenes tengan el mismo tamaño
    if image.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Crear máscara donde hay calor (valores > 0)
    gray_heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_heatmap, 1, 255, cv2.THRESH_BINARY)
    
    # Aplicar overlay solo donde hay calor
    overlay = image.copy()
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    
    # Combinar usando la máscara
    result = image.copy()
    result[mask > 0] = overlay[mask > 0]
    
    return result


def extract_dominant_colors(image: np.ndarray, n_colors: int = 5) -> List[Tuple[int, int, int]]:
    """
    Extrae los colores dominantes de una imagen usando K-means
    
    Args:
        image: Imagen en formato BGR
        n_colors: Número de colores dominantes a extraer
    
    Returns:
        Lista de colores RGB como tuplas
    """
    # Convertir BGR a RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Reshape para K-means (pixels x 3)
    pixels = image_rgb.reshape(-1, 3)
    
    # Aplicar K-means
    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    # Obtener colores dominantes
    colors = kmeans.cluster_centers_.astype(int)
    
    # Ordenar por frecuencia
    labels = kmeans.labels_
    counts = np.bincount(labels)
    indices = np.argsort(-counts)  # Ordenar de mayor a menor
    
    sorted_colors = [tuple(colors[i]) for i in indices]
    
    return sorted_colors


def analyze_color_similarity(detected_colors: List[Tuple[int, int, int]], 
                            brand_colors: Dict[str, List[Tuple[int, int, int]]]) -> Dict[str, float]:
    """
    Analiza la similitud entre colores detectados y colores corporativos
    
    Args:
        detected_colors: Colores extraídos del logo
        brand_colors: Diccionario de colores corporativos por marca
    
    Returns:
        Diccionario con scores de similitud por marca
    """
    def color_distance(c1: Tuple[int, int, int], c2: Tuple[int, int, int]) -> float:
        """Calcula distancia euclidiana entre dos colores RGB"""
        return np.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))
    
    similarities = {}
    
    for brand, brand_color_list in brand_colors.items():
        # Calcular distancia mínima entre colores detectados y corporativos
        min_distances = []
        for detected_color in detected_colors[:3]:  # Top 3 colores
            distances = [color_distance(detected_color, bc) for bc in brand_color_list]
            min_distances.append(min(distances))
        
        # Score de similitud (inverso de la distancia, normalizado)
        avg_distance = np.mean(min_distances)
        similarity = max(0, 1 - (avg_distance / 441.67))  # 441.67 = max distance en RGB
        similarities[brand] = similarity
    
    return similarities


def create_color_palette_image(colors: List[Tuple[int, int, int]], 
                               width: int = 400, height: int = 100) -> np.ndarray:
    """
    Crea una imagen mostrando la paleta de colores
    
    Args:
        colors: Lista de colores RGB
        width: Ancho de la imagen
        height: Alto de la imagen
    
    Returns:
        Imagen con la paleta de colores
    """
    palette = np.zeros((height, width, 3), dtype=np.uint8)
    
    n_colors = len(colors)
    if n_colors == 0:
        return palette
    
    segment_width = width // n_colors
    
    for i, color in enumerate(colors):
        x_start = i * segment_width
        x_end = (i + 1) * segment_width if i < n_colors - 1 else width
        # Convertir RGB a BGR para OpenCV
        bgr_color = (color[2], color[1], color[0])
        palette[:, x_start:x_end] = bgr_color
    
    return palette


def analyze_logo_size(bbox: Tuple[int, int, int, int], 
                     image_shape: Tuple[int, int, int]) -> Dict[str, any]:
    """
    Analiza el tamaño del logo detectado
    
    Args:
        bbox: Bounding box (x1, y1, x2, y2)
        image_shape: Shape de la imagen (height, width, channels)
    
    Returns:
        Diccionario con análisis de tamaño
    """
    x1, y1, x2, y2 = bbox
    height, width = image_shape[:2]
    
    # Calcular área del logo
    logo_width = x2 - x1
    logo_height = y2 - y1
    logo_area = logo_width * logo_height
    
    # Calcular área de la imagen
    image_area = width * height
    
    # Porcentaje del frame
    percentage = (logo_area / image_area) * 100
    
    # Clasificar tamaño
    if percentage < 5:
        size_category = "Pequeño"
        prominence = "Baja"
    elif percentage < 15:
        size_category = "Mediano"
        prominence = "Media"
    elif percentage < 30:
        size_category = "Grande"
        prominence = "Alta"
    else:
        size_category = "Muy Grande"
        prominence = "Muy Alta"
    
    # Calcular aspect ratio
    aspect_ratio = logo_width / logo_height if logo_height > 0 else 0
    
    return {
        "width": logo_width,
        "height": logo_height,
        "area_pixels": logo_area,
        "percentage_of_frame": percentage,
        "size_category": size_category,
        "prominence": prominence,
        "aspect_ratio": aspect_ratio
    }


def get_brand_colors() -> Dict[str, List[Tuple[int, int, int]]]:
    """
    Retorna los colores corporativos de las marcas conocidas
    
    Returns:
        Diccionario con colores RGB por marca
    """
    return {
        "coca-cola": [
            (255, 0, 0),      # Rojo Coca-Cola
            (255, 255, 255),  # Blanco
            (0, 0, 0)         # Negro
        ],
        "coke": [
            (255, 0, 0),      # Rojo Coca-Cola
            (255, 255, 255),  # Blanco
            (0, 0, 0)         # Negro
        ],
        "pepsi": [
            (0, 82, 180),     # Azul Pepsi
            (255, 0, 0),      # Rojo Pepsi
            (255, 255, 255)   # Blanco
        ]
    }


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """
    Convierte RGB a formato hexadecimal
    
    Args:
        rgb: Tupla RGB
    
    Returns:
        String en formato #RRGGBB
    """
    return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])


def get_color_name(rgb: Tuple[int, int, int]) -> str:
    """
    Obtiene el nombre aproximado del color
    
    Args:
        rgb: Tupla RGB
    
    Returns:
        Nombre del color
    """
    r, g, b = rgb
    
    # Convertir a HSV para mejor clasificación
    h, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
    h = h * 360
    s = s * 100
    v = v * 100
    
    # Clasificar por saturación y valor primero
    if s < 10 and v > 90:
        return "Blanco"
    elif s < 10 and v < 10:
        return "Negro"
    elif s < 10:
        return "Gris"
    
    # Clasificar por matiz
    if h < 15 or h >= 345:
        return "Rojo"
    elif h < 45:
        return "Naranja"
    elif h < 75:
        return "Amarillo"
    elif h < 150:
        return "Verde"
    elif h < 210:
        return "Cian"
    elif h < 270:
        return "Azul"
    elif h < 330:
        return "Magenta"
    else:
        return "Rojo"
