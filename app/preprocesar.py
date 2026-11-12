from pathlib import Path

# Carpetas del proyecto
RAIZ = Path(__file__).resolve().parent.parent
PENDIENTES = RAIZ / "imagenes" / "originales" / "pendientes"

# Formatos admitidos
EXTENSIONES = {".jpg", ".jpeg", ".png", ".heic"}

# Localizar imágenes
imagenes = sorted(
    archivo
    for archivo in PENDIENTES.iterdir()
    if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES
)

print(f"Carpeta: {PENDIENTES}")
print(f"Imágenes pendientes: {len(imagenes)}")