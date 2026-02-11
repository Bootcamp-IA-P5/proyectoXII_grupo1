from ultralytics import YOLO
import os
from pathlib import Path

def main():
    """
    Entrena modelo YOLO con dataset multi-marca (Coca-Cola y Pepsi)
    """
    # Buscar el archivo data.yaml del dataset descargado
    dataset_path = Path("Pepsi-and-CocaCola-Images-1")  # Nombre del dataset de Roboflow
    
    if not dataset_path.exists():
        print("❌ Dataset no encontrado. Ejecuta primero: python download_dataset.py")
        return
    
    data_yaml = dataset_path / "data.yaml"
    
    if not data_yaml.exists():
        print(f"❌ No se encontró {data_yaml}")
        return
    
    print(f"📂 Usando dataset: {data_yaml}")
    
    # Cargar modelo base YOLOv8 nano
    print("🔄 Cargando modelo YOLOv8n...")
    model = YOLO("yolov8n.pt")
    
    # Entrenar
    print("🚀 Iniciando entrenamiento...")
    print("   - Épocas: 50")
    print("   - Tamaño imagen: 640")
    print("   - Device: CPU (cambia a 0 si tienes GPU)")
    
    results = model.train(
        data=str(data_yaml),
        epochs=50,
        imgsz=640,
        device='cpu',  # Cambia a 0 si tienes GPU NVIDIA
        batch=8,  # Reduce si te quedas sin memoria
        name='coca_pepsi_model',
        patience=10,  # Early stopping
        save=True,
        plots=True
    )
    
    print("\n✅ Entrenamiento completado!")
    print(f"📁 Modelo guardado en: runs/detect/coca_pepsi_model/weights/best.pt")
    print("\n💡 Para usar el nuevo modelo, copia:")
    print("   cp runs/detect/coca_pepsi_model/weights/best.pt models/best_multi.pt")

if __name__ == "__main__":
    main()