from pathlib import Path
import os
import json

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient


RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

endpoint = os.environ["AZURE_AI_PROJECT_ENDPOINT"]
agente = os.environ["AZURE_AI_AGENT_NAME"]

IMAGEN_URL = "https://almacenamientowus3.blob.core.windows.net/pyphotoai/mini-20260104_103107.jpg?sp=r&st=2026-09-15T06:15:36Z&se=2026-09-16T10:00:00Z&spr=https&sv=2026-02-06&sr=b&sig=fIdeJvMkVI8ZJyr%2FC%2FHpke5VsHHHL0QktUGI2wfQT7Y%3D"


with DefaultAzureCredential() as credencial:
    with AIProjectClient(
        endpoint=endpoint,
        credential=credencial,
    ) as proyecto:
        with proyecto.get_openai_client() as cliente:
            print(f"Analizando fotografía con {agente}...")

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
                                "image_url": IMAGEN_URL,
                            },
                        ],
                    }
                ],
                extra_body={
                    "agent_reference": {
                        "name": agente,
                        "type": "agent_reference",
                    }
                },
            )

            print("Respuesta del agente:")
            print(respuesta.output_text)
            datos = json.loads(respuesta.output_text)

            print("Descripción:", datos["descripcion"])
            print("Temas:", datos["tema"])
            print("Personas:", datos["personas"]["cantidad"])