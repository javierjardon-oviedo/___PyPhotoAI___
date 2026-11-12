from pathlib import Path
import os
import requests

from dotenv import load_dotenv
from azure.identity import AzureCliCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

SEARCH_ENDPOINT = os.environ["AZURE_SEARCH_ENDPOINT"]
INDEX_NAME = os.environ["AZURE_SEARCH_INDEX"]

SEMANTIC_CONFIG_NAME = "pyphotoai-semantic"

# Si al crearla usaste exactamente el nombre que veníamos usando:
KNOWLEDGE_SOURCE_NAME = "ks-pyphotoai-index"

API_VERSION = "2026-08-01-preview"


# ============================================================
# CREDENCIAL
# ============================================================

credencial = AzureCliCredential()


# ============================================================
# 1. CORREGIR CONFIGURACIÓN SEMÁNTICA DEL ÍNDICE
# ============================================================

print()
print("Actualizando configuración semántica...")


cliente_indices = SearchIndexClient(
    endpoint=SEARCH_ENDPOINT,
    credential=credencial,
)

indice = cliente_indices.get_index(
    INDEX_NAME
)


indice.semantic_search = SemanticSearch(

    configurations=[

        SemanticConfiguration(

            name=SEMANTIC_CONFIG_NAME,

            prioritized_fields=SemanticPrioritizedFields(

                # ------------------------------------------------
                # EL NOMBRE REAL DEL FICHERO ES EL TÍTULO
                # ------------------------------------------------

                title_field=SemanticField(
                    field_name="nombre_imagen"
                ),

                # ------------------------------------------------
                # CONTENIDO DESCRIPTIVO
                #
                # IMPORTANTE:
                # NO usamos texto_ia aquí.
                # Era el que provocaba que "CALLE DE SANTIAGO"
                # compitiese con Santiago como persona.
                # ------------------------------------------------

                content_fields=[

                    SemanticField(
                        field_name="descripcion"
                    ),

                ],

                # ------------------------------------------------
                # DATOS ESTRUCTURADOS DE IA
                #
                # PERSONAS VA PRIMERO.
                # ------------------------------------------------

                keywords_fields=[

                    SemanticField(
                        field_name="personas_identificacion"
                    ),

                    SemanticField(
                        field_name="tema"
                    ),

                    SemanticField(
                        field_name="actividad"
                    ),

                    SemanticField(
                        field_name="objetos"
                    ),

                    SemanticField(
                        field_name="entorno"
                    ),

                    SemanticField(
                        field_name="lugar"
                    ),

                    SemanticField(
                        field_name="momento_periodo_dia"
                    ),

                    SemanticField(
                        field_name="momento_estacion"
                    ),

                    SemanticField(
                        field_name="momento_meteorologia"
                    ),

                    SemanticField(
                        field_name="animales"
                    ),
                ],
            ),
        )
    ],

    default_configuration_name=SEMANTIC_CONFIG_NAME,
)


cliente_indices.create_or_update_index(
    indice
)


print(
    f"OK - configuración semántica actualizada: "
    f"{SEMANTIC_CONFIG_NAME}"
)


# ============================================================
# 2. ACTUALIZAR KNOWLEDGE SOURCE
# ============================================================

print()
print(
    f"Actualizando Knowledge Source: "
    f"{KNOWLEDGE_SOURCE_NAME}"
)


token = credencial.get_token(
    "https://search.azure.com/.default"
).token


url = (
    f"{SEARCH_ENDPOINT}"
    f"/knowledgesources/"
    f"{KNOWLEDGE_SOURCE_NAME}"
    f"?api-version={API_VERSION}"
)


headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json",
}


# ============================================================
# CAMPOS QUE FOUNDRY PUEDE BUSCAR
#
# NO incluimos texto_ia.
# Evitamos que una aparición casual de "Santiago" dentro
# de ese texto agregado domine la búsqueda.
# ============================================================

search_fields = [

    {"name": "descripcion"},

    {"name": "personas_identificacion"},

    {"name": "tema"},

    {"name": "actividad"},

    {"name": "objetos"},

    {"name": "entorno"},

    {"name": "lugar"},

    {"name": "momento_periodo_dia"},

    {"name": "momento_estacion"},

    {"name": "momento_meteorologia"},

    {"name": "animales"},
]


# ============================================================
# CAMPOS QUE DEBEN VOLVER A FOUNDRY COMO GROUNDING
#
# nombre_imagen es fundamental.
# Así deja de inventarse nombres y deja de responder img_xxx.
# ============================================================

source_data_fields = [

    {"name": "nombre_imagen"},

    {"name": "descripcion"},

    {"name": "personas_identificacion"},

    {"name": "tema"},

    {"name": "actividad"},

    {"name": "objetos"},

    {"name": "entorno"},

    {"name": "lugar"},

    {"name": "momento_periodo_dia"},

    {"name": "momento_estacion"},

    {"name": "momento_meteorologia"},

    {"name": "personas_cantidad"},

    {"name": "personas_grupos_edad"},

    {"name": "personas_sexo_aparente"},

    {"name": "personas_identificacion_completa"},

    {"name": "animales"},

    # EXIF que puede ser útil devolver
    {"name": "fecha"},
    {"name": "hora"},
    {"name": "fabricante"},
    {"name": "modelo"},
    {"name": "GPS_lat"},
    {"name": "GPS_lon"},
]


payload = {

    "name": KNOWLEDGE_SOURCE_NAME,

    "kind": "searchIndex",

    "description": (
        "Fotografías de PyPhotoAI. "
        "Cada documento representa exactamente una fotografía. "
        "El campo nombre_imagen contiene el nombre real del fichero. "
        "El campo personas_identificacion contiene exclusivamente "
        "las personas identificadas en la fotografía."
    ),

    "searchIndexParameters": {

        "searchIndexName": INDEX_NAME,

        "semanticConfigurationName":
            SEMANTIC_CONFIG_NAME,

        "searchFields":
            search_fields,

        "sourceDataFields":
            source_data_fields,
    },
}


respuesta = requests.put(
    url,
    headers=headers,
    json=payload,
    timeout=60,
)


if respuesta.status_code not in (
    200,
    201,
    204,
):

    print()
    print("ERROR ACTUALIZANDO KNOWLEDGE SOURCE")
    print(
        "Código:",
        respuesta.status_code
    )

    print(
        respuesta.text
    )

    raise RuntimeError(
        "No se pudo actualizar "
        "la Knowledge Source."
    )


print(
    "OK - Knowledge Source actualizada."
)


# ============================================================
# RESULTADO
# ============================================================

print()
print("CONFIGURACIÓN TERMINADA")
print()
print(
    "Índice:",
    INDEX_NAME
)
print(
    "Knowledge Source:",
    KNOWLEDGE_SOURCE_NAME
)
print(
    "Título:",
    "nombre_imagen"
)
print(
    "Personas:",
    "personas_identificacion"
)
print(
    "Texto agregado texto_ia:",
    "FUERA de la búsqueda semántica"
)