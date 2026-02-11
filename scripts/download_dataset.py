"""
Script para descargar dataset de Coca-Cola y Pepsi desde Roboflow
"""
import os
from dotenv import load_dotenv
from roboflow import Roboflow

# Cargar variables de entorno
load_dotenv()

def download_dataset():
    """Descarga el dataset de Roboflow"""
    api_key = os.getenv('ROBOFLOW_API_KEY')
    
    if not api_key:
        raise ValueError("❌ ROBOFLOW_API_KEY no encontrada en .env")
    
    print(f"🔍 Usando API Key: {api_key[:15]}...")
    print("🔄 Conectando con Roboflow...")
    
    try:
        rf = Roboflow(api_key=api_key)
        
        # Dataset público de Coca-Cola y Pepsi que SÍ existe
        print("📥 Descargando dataset coca-pepsi...")
        project = rf.workspace("my-workspace-7m1hi").project("pepsi-and-cocacola-images")
        dataset = project.version(1).download("yolov8")
        
        print(f"✅ Dataset descargado en: {dataset.location}")
        print(f"📁 Archivo de configuración: {dataset.location}/data.yaml")
        
        return dataset.location
        
    except Exception as e:
        print(f"\n❌ Error al descargar: {e}")
        print("\n💡 Solución:")
        print("   1. Ve a https://app.roboflow.com/")
        print("   2. Inicia sesión (o crea cuenta gratuita)")
        print("   3. Ve a Settings → Roboflow API")
        print("   4. Copia tu NUEVA API key")
        print("   5. Actualiza el .env: ROBOFLOW_API_KEY=tu_nueva_key")
        print("   6. Vuelve a ejecutar: python download_dataset.py")
        raise

if __name__ == "__main__":
    try:
        location = download_dataset()
        print("\n✅ ¡Listo! Ahora puedes entrenar el modelo con:")
        print(f"   python src/training/train.py")
    except Exception as e:
        print(f"❌ Error: {e}")
