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
    Procesa un video frame por frame, detecta marcas y guarda el video con anotaciones
    
    Args:
        model: Modelo YOLO entrenado
        video_path: Ruta al video de entrada
        output_path: Ruta donde guardar el video procesado (opcional)
        class_names: Diccionario con nombres de clases {0: "logo_cocacola"}
    
    Returns:
        dict: Estadísticas de detección (tiempo total, tiempo con detección, porcentaje)
    """
    # Abrir el video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {video_path}")
    
    # Obtener propiedades del video
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video: {Path(video_path).name}")
    print(f"   Resolución: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Total frames: {total_frames}")
    
    # Preparar video de salida si se especifica
    if output_path is None:
        output_path = str(Path(video_path).stem) + "_processed.mp4"
    
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Contadores para estadísticas
    frames_with_detection = 0
    total_detections = 0
    frame_count = 0
    
    print("\n🔄 Procesando video...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Realizar detección en el frame actual
        results = model(frame, verbose=False)
        
        # Procesar resultados
        detections_in_frame = 0
        if len(results[0].boxes) > 0:
            frames_with_detection += 1
            detections_in_frame = len(results[0].boxes)
            total_detections += detections_in_frame
            
            # Dibujar bounding boxes y etiquetas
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
                
                # Dibujar bounding box (verde)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Preparar texto con nombre y confianza
                label = f"{class_name} {confidence:.2%}"
                
                # Calcular tamaño del texto para fondo
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                
                # Dibujar fondo para el texto (abajo)
                cv2.rectangle(
                    frame,
                    (x1, y2),
                    (x1 + text_width, y2 + text_height + baseline + 10),
                    (0, 0, 0),
                    -1
                )
                
                # Dibujar texto (abajo)
                cv2.putText(
                    frame,
                    label,
                    (x1, y2 + text_height + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
        
        # Mostrar progreso cada 30 frames
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"   Progreso: {progress:.1f}% ({frame_count}/{total_frames} frames)")
        
        # Escribir frame procesado al video de salida
        out.write(frame)
    
    # Liberar recursos
    cap.release()
    out.release()
    
    # Calcular estadísticas
    total_time = total_frames / fps
    detection_time = frames_with_detection / fps
    percentage = (detection_time / total_time) * 100 if total_time > 0 else 0
    
    stats = {
        "total_frames": total_frames,
        "frames_with_detection": frames_with_detection,
        "total_detections": total_detections,
        "total_time_seconds": total_time,
        "detection_time_seconds": detection_time,
        "percentage": percentage,
        "output_video": output_path
    }
    
    # Mostrar estadísticas
    print("\n✅ Procesamiento completado!")
    print(f"   Frames con detección: {frames_with_detection}/{total_frames}")
    print(f"   Total detecciones: {total_detections}")
    print(f"   Tiempo total: {total_time:.2f} segundos")
    print(f"   Tiempo con detección: {detection_time:.2f} segundos")
    print(f"   Porcentaje: {percentage:.2f}%")
    print(f"   Video guardado en: {output_path}")
    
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