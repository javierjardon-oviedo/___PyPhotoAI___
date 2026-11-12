from pathlib import Path
from datetime import datetime, timedelta, timezone
import os
import json

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.storage.blob import (
    BlobServiceClient,
    BlobSasPermissions,
    generate_blob_sas,
)
from azure.ai.projects import AIProjectClient


RAIZ = Path(__file__).resolve().parent.parent
REDUCIDAS = RAIZ / "imagenes" / "reducidas" / "pendientes"

CUENTA = "almacenamientowus3"
CONTENEDOR = "pyphotoai"
URL_CUENTA = f"https://{CUENTA}.blob.core.windows.net"

load_dotenv(RAIZ / ".env")


def subir_y_generar_sas(
    ruta: Path,
    credencial,
) -> tuple[str, str]:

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


def borrar_blob(
    nombre_blob: str,
    credencial,
):
    servicio = BlobServiceClient(
        account_url=URL_CUENTA,
        credential=credencial,
    )

    blob = servicio.get_blob_client(
        container=CONTENEDOR,
        blob=nombre_blob,
    )

    blob.delete_blob()


def documentar_imagen(
    url: str,
    credencial,
) -> dict:

    with AIProjectClient(
        endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"],
        credential=credencial,
    ) as proyecto:

        with proyecto.get_openai_client() as cliente:

            respuesta = cliente.responses.create(
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "Analiza esta fotografía y devuelve "
                                    "exclusivamente el JSON establecido "
                                    "en tus instrucciones."
                                ),
                            },
                            {
                                "type": "input_image",
                                "image_url": url,
                            },
                        ],
                    }
                ],
                extra_body={
                    "agent_reference": {
                        "name": os.environ["AZURE_AI_AGENT_NAME"],
                        "type": "agent_reference",
                    }
                },
            )

    datos = json.loads(respuesta.output_text)

    if not isinstance(datos, dict):
        raise ValueError(
            "La respuesta del agente no es un objeto JSON."
        )

    if not isinstance(datos.get("descripcion"), str):
        raise ValueError(
            "La respuesta no contiene una descripción válida."
        )

    return datos

miniaturas = sorted(
    REDUCIDAS.glob("mini-*.jpg")
)

if not miniaturas:
    raise FileNotFoundError(
        "No hay miniaturas en imagenes/reducidas/pendientes."
    )

credencial = DefaultAzureCredential()

resultados = []

for posicion, ruta in enumerate(miniaturas, start=1):
    print(
        f"Procesando {posicion}/{len(miniaturas)}: "
        f"{ruta.name}"
    )

    nombre_blob = None

    try:
        nombre_blob, url_sas = subir_y_generar_sas(
            ruta,
            credencial,
        )

        datos = documentar_imagen(
            url_sas,
            credencial,
        )

        borrar_blob(
            nombre_blob,
            credencial,
        )

        resultados.append(
            {
                "imagen": ruta.name,
                "estado": "ok",
                "resultado": datos,
            }
        )

        print("OK")
        print()

    except Exception as error:
        resultados.append(
            {
                "imagen": ruta.name,
                "estado": "error",
                "error": str(error),
            }
        )

        print("ERROR")
        print()

print()
print("RESULTADO FINAL:")
print()

print(
    json.dumps(
        resultados,
        ensure_ascii=False,
        indent=2,
    )
)