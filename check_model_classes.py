from ultralytics import YOLO

try:
    model = YOLO("models/best.pt")
    print("Clases entrenadas en el modelo:")
    print(model.names)
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
