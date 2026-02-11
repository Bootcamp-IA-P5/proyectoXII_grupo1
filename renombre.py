from pathlib import Path

ruta = Path("data/converted/")
prefijo = "coca_"

# Obtener imágenes ordenadas
imagenes = sorted(ruta.glob("*.jpg"))

# Renombrar
for indice, archivo in enumerate(imagenes, start=1):
    nombre_nuevo = ruta / f"{prefijo}{indice:03d}.jpg"
    archivo.rename(nombre_nuevo)
    print(f"Renombrado: {archivo.name} → {nombre_nuevo.name}")