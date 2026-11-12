from pathlib import Path
from datetime import datetime, timedelta, timezone

from azure.identity import DefaultAzureCredential
from azure.storage.blob import (
    BlobServiceClient,
    BlobSasPermissions,
    generate_blob_sas,
)


RAIZ = Path(__file__).resolve().parent.parent
REDUCIDAS = RAIZ / "imagenes" / "reducidas" / "pendientes"

CUENTA = "almacenamientowus3"
CONTENEDOR = "pyphotoai"

URL_CUENTA = f"https://{CUENTA}.blob.core.windows.net"


def subir_y_generar_sas(ruta: Path) -> tuple[str, str]:
    credencial = DefaultAzureCredential()

    servicio = BlobServiceClient(
        account_url=URL_CUENTA,
        credential=credencial,
    )

    nombre_blob = ruta.name

    blob = servicio.get_blob_client(
        container=CONTENEDOR,
        blob=nombre_blob,
    )

    with ruta.open("rb") as archivo:
        blob.upload_blob(
            archivo,
            overwrite=True,
        )

    ahora = datetime.now(timezone.utc)
    caducidad = ahora + timedelta(minutes=15)

    clave_delegacion = servicio.get_user_delegation_key(
        key_start_time=ahora - timedelta(minutes=1),
        key_expiry_time=caducidad,
    )

    sas = generate_blob_sas(
        account_name=CUENTA,
        container_name=CONTENEDOR,
        blob_name=nombre_blob,
        user_delegation_key=clave_delegacion,
        permission=BlobSasPermissions(read=True),
        start=ahora - timedelta(minutes=1),
        expiry=caducidad,
    )

    url_sas = f"{blob.url}?{sas}"

    return nombre_blob, url_sas


def borrar_blob(nombre_blob: str):
    credencial = DefaultAzureCredential()

    servicio = BlobServiceClient(
        account_url=URL_CUENTA,
        credential=credencial,
    )

    blob = servicio.get_blob_client(
        container=CONTENEDOR,
        blob=nombre_blob,
    )

    blob.delete_blob()


miniaturas = sorted(REDUCIDAS.glob("mini-*.jpg"))

if not miniaturas:
    raise FileNotFoundError("No hay miniaturas para probar.")

ruta = miniaturas[0]

print(f"Imagen: {ruta.name}")

nombre_blob, url_sas = subir_y_generar_sas(ruta)

print()
print("Blob subido.")
print(f"Nombre: {nombre_blob}")
print()
print("URL SAS:")
print(url_sas)

input("\nPulsa INTRO cuando quieras borrar el blob...")

borrar_blob(nombre_blob)

print("Blob borrado.")