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
    model = YOLO("models/pretrained/yolov8n.pt")
    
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
    
    # Buscar el modelo entrenado
    best_model_path = Path("runs/detect/coca_pepsi_model2/weights/best.pt")
    if not best_model_path.exists():
        # Buscar en cualquier carpeta coca_pepsi_model*
        possible_paths = list(Path("runs/detect").glob("coca_pepsi_model*/weights/best.pt"))
        if possible_paths:
            best_model_path = possible_paths[0]
    
    if best_model_path.exists():
        print(f"📁 Modelo guardado en: {best_model_path}")
        
        # Copiar automáticamente a models/best.pt
        import shutil
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        # Hacer backup del modelo anterior
        old_model = models_dir / "best.pt"
        if old_model.exists():
            backup_path = models_dir / "best_backup.pt"
            shutil.copy(old_model, backup_path)
            print(f"💾 Backup del modelo anterior: {backup_path}")
        
        # Copiar nuevo modelo
        shutil.copy(best_model_path, old_model)
        print(f"✅ Nuevo modelo copiado a: {old_model}")
        print("\n🎉 ¡El modelo multi-marca está listo para usar!")
        print("   Reinicia la app de Streamlit para usar el nuevo modelo.")
    else:
        print(f"⚠️  No se encontró el modelo en: {best_model_path}")
        print("   Revisa la carpeta runs/detect/ manualmente")

if __name__ == "__main__":
    main()