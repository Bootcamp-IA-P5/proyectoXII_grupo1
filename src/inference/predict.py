from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import io

def process_image(model, image_path, class_names=None, save_annotated=False):
    """
    Procesa una imagen y devuelve las detecciones con información detallada
    
    Args:
        model: Modelo YOLO entrenado
        image_path: Ruta a la imagen
        class_names: Diccionario con nombres de clases {0: "logo_cocacola"}
        save_annotated: Si True, guarda la imagen con anotaciones
    
    Returns:
        dict: Información de las detecciones
    """
    results = model(image_path, verbose=False)
    
    detections = []
    annotated_image = None
    
    if len(results[0].boxes) > 0:
        # Leer imagen original
        img = cv2.imread(str(image_path))
        if img is None:
            # Intentar con PIL si cv2 falla
            pil_img = Image.open(image_path)
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        annotated_image = img.copy()
        
        for box in results[0].boxes:
            # Obtener coordenadas del bounding box
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Obtener confianza y clase
            confidence = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            
            # Obtener nombre de la clase
            if class_names:
                class_name = class_names.get(class_id, f"Clase {class_id}")
            else:
                class_name = f"Clase {class_id}"
            
            # Recortar imagen del bounding box
            cropped = annotated_image[y1:y2, x1:x2]
            
            # Dibujar bounding box (verde)
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Preparar texto con nombre y confianza
            label = f"{class_name} {confidence:.2%}"
            
            # Calcular tamaño del texto para fondo
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Dibujar fondo para el texto (abajo)
            cv2.rectangle(
                annotated_image,
                (x1, y2),
                (x1 + text_width, y2 + text_height + baseline + 10),
                (0, 0, 0),
                -1
            )
            
            # Dibujar texto (abajo)
            cv2.putText(
                annotated_image,
                label,
                (x1, y2 + text_height + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            detections.append({
                "class_name": class_name,
                "class_id": class_id,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "cropped_image": cropped
            })
        
        # Guardar imagen anotada si se solicita
        if save_annotated:
            output_path = str(Path(image_path).stem) + "_annotated.jpg"
            cv2.imwrite(output_path, annotated_image)
    
    return {
        "image_path": str(image_path),
        "detections": detections,
        "num_detections": len(detections),
        "annotated_image": annotated_image
    }

def process_video(model, video_path, output_path=None, class_names=None):
    """
    Procesa un video frame por frame con TRACKING de objetos.
    Dibuja estelas de movimiento y mantiene IDs consistentes.
    
    Args:
        model: Modelo YOLO entrenado
        video_path: Ruta al video de entrada
        output_path: Ruta donde guardar el video procesado (opcional)
        class_names: Diccionario con nombres de clases
    
    Returns:
        dict: Estadísticas de detección
    """
    # Abrir el video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {video_path}")
    
    # Obtener propiedades
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video: {Path(video_path).name}")
    print(f"   Resolución: {width}x{height}")
    print(f"   FPS: {fps}")
    
    # Salida
    if output_path is None:
        output_path = str(Path(video_path).stem) + "_processed.mp4"
    
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Variables de estado
    stats = {
        "total_frames": 0,
        "frames_with_detection": 0,
        "total_detections": 0,
        "total_time_seconds": 0,
        "detection_time_seconds": 0,
        "percentage": 0,
        "output_video": output_path,
        "detailed_detections": []  # Lista para guardar datos frame a frame
    }
    
    # Historial para dibujar estelas: {track_id: [(x, y), ...]}
    track_history = {}
    
    print("\n🔄 Procesando video con Tracking...")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        stats["total_frames"] += 1
        current_time_sec = stats["total_frames"] / fps
        
        # --- TRACKING ---
        results = model.track(frame, persist=True, tracker="botsort.yaml", verbose=False)
        
        frame_has_detection = False
        
        if results[0].boxes:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            
            if results[0].boxes.id is not None:
                track_ids = results[0].boxes.id.int().cpu().tolist()
            else:
                track_ids = [None] * len(boxes)
                
            confs = results[0].boxes.conf.cpu().numpy()
            cls_ids = results[0].boxes.cls.cpu().numpy()
            
            for box, track_id, conf, cls_id in zip(boxes, track_ids, confs, cls_ids):
                if conf < 0.25: continue
                
                frame_has_detection = True
                stats["total_detections"] += 1
                
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                
                # Calcular calidad (confianza * tamaño relativo * centralidad)
                frame_area = width * height
                detection_area = w * h
                size_ratio = detection_area / frame_area
                
                # Penalización por estar en los bordes (opcional, simple por ahora)
                quality_score = conf * (1 + size_ratio * 10) # Dar peso al tamaño
                quality_label = "Alta" if quality_score > 0.6 else "Media" if quality_score > 0.4 else "Baja"
                
                if class_names:
                    class_name = class_names.get(int(cls_id), str(int(cls_id)))
                else:
                    class_name = str(int(cls_id))
                
                # Guardar datos detallados
                stats["detailed_detections"].append({
                    "frame": stats["total_frames"],
                    "time_sec": round(current_time_sec, 2),
                    "track_id": track_id if track_id is not None else -1,
                    "class_name": class_name,
                    "confidence": round(float(conf), 4),
                    "bbox": [x1, y1, x2, y2],
                    "center": (int(center_x), int(center_y)),
                    "size_ratio": round(size_ratio, 4),
                    "quality_score": round(float(quality_score), 4),
                    "quality_label": quality_label
                })
                
                # --- DIBUJAR ESTELA (TRACKING) ---
                if track_id is not None:

                    # Centro del bounding box
                    center = (float(x1 + x2) / 2, float(y1 + y2) / 2)
                    
                    # Inicializar historial
                    if track_id not in track_history:
                        track_history[track_id] = []
                    
                    # Añadir posición
                    track_history[track_id].append(center)
                    
                    # Limitar longitud de la estela (30 frames)
                    if len(track_history[track_id]) > 30:
                        track_history[track_id].pop(0)
                    
                    # Dibujar línea
                    points = np.hstack(track_history[track_id]).astype(np.int32).reshape((-1, 1, 2))
                    # Color diferente según marca
                    trail_color = (255, 100, 100) if 'coke' in class_name.lower() or 'coca' in class_name.lower() else (255, 200, 100)
                    cv2.polylines(frame, [points], isClosed=False, color=trail_color, thickness=3)
                
                # Color Bounding Box
                # Rojo para Coca-Cola, Azul para Pepsi (BGR)
                color = (0, 0, 255) if 'coke' in class_name.lower() or 'coca' in class_name.lower() else (255, 100, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Etiqueta mejorada con ID
                label = f"#{track_id} {class_name} {conf:.1f}" if track_id is not None else f"{class_name} {conf:.2f}"
                
                (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y2), (x1 + text_width, y2 + text_height + 10), color, -1)
                cv2.putText(frame, label, (x1, y2 + text_height + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if frame_has_detection:
            stats["frames_with_detection"] += 1
            
        # Progreso en consola
        if stats["total_frames"] % 30 == 0:
            print(f"   Frame {stats['total_frames']}/{total_frames}")
            
        out.write(frame)
    
    cap.release()
    out.release()
    
    # Calcular estadísticas finales
    if stats["total_frames"] > 0:
        stats["total_time_seconds"] = stats["total_frames"] / fps
        stats["detection_time_seconds"] = stats["frames_with_detection"] / fps
        stats["percentage"] = (stats["detection_time_seconds"] / stats["total_time_seconds"]) * 100
    
    return stats

def get_model(model_path="models/best.pt"):
    """Carga el modelo YOLO"""
    return YOLO(model_path)

def get_class_names(model=None):
    """Obtiene los nombres de las clases"""
    if model is not None and hasattr(model, 'names'):
        return model.names
    return {0: "logo_cocacola"}

def main():
    """Función principal para procesar imágenes"""
    model = get_model()
    class_names = get_class_names(model)
    
    # Procesar imagen de prueba
    image_path = "tests/test1.jpg"
    if Path(image_path).exists():
        print("📷 Procesando imagen...")
        result = process_image(model, image_path, class_names=class_names, save_annotated=True)
        print(f"✅ Detecciones encontradas: {result['num_detections']}")
        for i, det in enumerate(result['detections'], 1):
            print(f"   {i}. {det['class_name']} - Confianza: {det['confidence']:.2%}")
    else:
        print(f"❌ No se encontró la imagen: {image_path}")

if __name__ == "__main__":
    main()