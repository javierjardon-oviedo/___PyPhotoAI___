"""
PyPhotoAI - AI metadata loader for Azure AI Search.

Loads AI-generated image descriptions and classification metadata from
rag_fotos.json into the pyphotoai-index Azure AI Search index.

The JSON file is the authoritative source for the data structure and
field types. The loader transforms nested attributes and subcategories
into searchable, filterable, and retrievable index fields.

Main processing flow:

    rag_fotos.json
        -> JSON parsing and validation
        -> attribute and subcategory extraction
        -> index schema completion
        -> semantic search configuration
        -> document merging
        -> document count verification
        -> semantic search test

The loader runs after the EXIF loader and preserves the existing image
metadata and calendar fields. Documents are matched using the same
technical identifier derived from the original image filename.

All classification attributes are retained, including tema.
Person counts and identification-completion indicators are stored as
integers, according to the JSON structure.

Semantic search uses the descripcion field through the
pyphotoai-semantic configuration.

Documents are uploaded in batches using merge_or_upload_documents
without deleting or recreating the existing index.
"""


from pathlib import Path
import hashlib
import json
import os
import time
import urllib.request
import urllib.error

from dotenv import load_dotenv
from azure.identity import AzureCliCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchField,
    SearchFieldDataType,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SearchIndexKnowledgeSource,
    SearchIndexKnowledgeSourceParameters,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

SEARCH_ENDPOINT = os.environ["AZURE_SEARCH_ENDPOINT"]
INDEX_NAME = os.environ["AZURE_SEARCH_INDEX"]
JSON_PATH = RAIZ / "datos" / "rag_fotos.json"
SEMANTIC_CONFIG_NAME = "pyphotoai-semantic"
KNOWLEDGE_SOURCE_NAME = "ks-pyphotoai-index"
KNOWLEDGE_BASE_NAME = "knowledgebase-pyphotoai"
AZURE_OPENAI_API_KEY = os.environ["AZURE_OPENAI_API_KEY"]


# ============================================================
# UTILIDADES
# ============================================================

def crear_id(nombre_imagen):
    """Mismo ID técnico que utiliza el primer cargador EXIF."""
    digest = hashlib.sha1(nombre_imagen.encode("utf-8")).hexdigest()
    return f"img_{digest}"


def limpiar(valor):
    if isinstance(valor, str):
        valor = valor.strip()
        return valor or None
    return valor


def lista_valores(valor):
    """Conserva cada valor del JSON como elemento de la colección."""
    if valor is None:
        return []
    valores = valor if isinstance(valor, list) else [valor]
    return [str(v).strip() for v in valores if limpiar(v) is not None]


def entero(valor):
    valor = limpiar(valor)
    return None if valor is None else int(valor)


# ============================================================
# DOCUMENTOS IA
# El primer cargador ya aporta los campos EXIF y de calendario.
# ============================================================

def documento_vacio(nombre):
    return {
        "id": crear_id(nombre),
        "descripcion": None,
        "tema": [],
        "actividad": [],
        "objetos": [],
        "entorno": None,
        "lugar": None,
        "momento_periodo_dia": None,
        "momento_estacion": None,
        "momento_meteorologia": None,
        "personas_cantidad": None,
        "personas_grupos_edad": [],
        "personas_sexo_aparente": [],
        "personas_identificacion": [],
        "personas_identificacion_completa": None,
        "animales": [],
    }


def convertir_registro(registro):
    """Convierte datos_imagen + parametros del JSON maestro."""
    datos_imagen = registro.get("datos_imagen") or {}
    nombre = limpiar(registro.get("nombre_imagen")) or limpiar(
        datos_imagen.get("nombre_imagen")
    )
    if not nombre:
        raise ValueError("Registro sin nombre_imagen")

    doc = documento_vacio(nombre)
    doc["descripcion"] = limpiar(datos_imagen.get("descripcion"))

    for parametro in registro.get("parametros") or []:
        atributo = limpiar(parametro.get("atributo"))
        subcategoria = limpiar(parametro.get("subcategoria"))
        valor = limpiar(parametro.get("valor"))
        if atributo is None or valor is None:
            continue

        if atributo in ("tema", "actividad", "objetos"):
            doc[atributo].extend(lista_valores(valor))

        elif atributo in ("entorno", "lugar"):
            doc[atributo] = str(valor)

        elif atributo == "momento":
            campo = {
                "periodo_dia": "momento_periodo_dia",
                "estacion": "momento_estacion",
                "meteorologia": "momento_meteorologia",
            }.get(subcategoria)
            if campo:
                doc[campo] = str(valor)

        elif atributo == "personas":
            if subcategoria == "cantidad":
                doc["personas_cantidad"] = entero(valor)
            elif subcategoria == "identificacion_completa":
                # El JSON maestro contiene 0/1: se conserva como entero.
                doc["personas_identificacion_completa"] = entero(valor)
            else:
                campo = {
                    "grupos_edad": "personas_grupos_edad",
                    "sexo_aparente": "personas_sexo_aparente",
                    "identificacion": "personas_identificacion",
                }.get(subcategoria)
                if campo:
                    doc[campo].extend(lista_valores(valor))

        elif atributo == "animales":
            # El JSON expresa especie en subcategoria y cantidad en valor.
            # Se conservan ambas piezas en cada elemento de la colección.
            if subcategoria:
                doc["animales"].append(f"{subcategoria}: {valor}")
            else:
                doc["animales"].extend(lista_valores(valor))

    return doc


# ============================================================
# CAMPOS IA DEL ÍNDICE
# ============================================================

def campos_ia():
    texto = dict(
        type=SearchFieldDataType.String,
        searchable=True,
        filterable=True,
        facetable=True,
        retrievable=True,
    )
    coleccion = dict(
        type=SearchFieldDataType.Collection(SearchFieldDataType.String),
        searchable=True,
        filterable=True,
        facetable=True,
        retrievable=True,
    )
    entero_filtrable = dict(
        type=SearchFieldDataType.Int32,
        filterable=True,
        sortable=True,
        facetable=True,
        retrievable=True,
    )

    return [
        SearchField(
            name="descripcion",
            type=SearchFieldDataType.String,
            searchable=True,
            retrievable=True,
        ),
        SearchField(name="tema", **coleccion),
        SearchField(name="actividad", **coleccion),
        SearchField(name="objetos", **coleccion),
        SearchField(name="entorno", **texto),
        SearchField(name="lugar", **texto),
        SearchField(name="momento_periodo_dia", **texto),
        SearchField(name="momento_estacion", **texto),
        SearchField(name="momento_meteorologia", **texto),
        SearchField(name="personas_cantidad", **entero_filtrable),
        SearchField(name="personas_grupos_edad", **coleccion),
        SearchField(name="personas_sexo_aparente", **coleccion),
        SearchField(name="personas_identificacion", **coleccion),
        SearchField(name="personas_identificacion_completa", **entero_filtrable),
        SearchField(name="animales", **coleccion),
    ]


def preparar_indice(credencial):
    cliente_indices = SearchIndexClient(
        endpoint=SEARCH_ENDPOINT,
        credential=credencial,
    )
    indice = cliente_indices.get_index(INDEX_NAME)
    existentes = {campo.name: campo for campo in indice.fields}
    definidos = campos_ia()

    # Azure AI Search no permite cambiar el tipo de un campo existente.
    incompatibles = [
        (campo.name, str(existentes[campo.name].type), str(campo.type))
        for campo in definidos
        if campo.name in existentes
        and existentes[campo.name].type != campo.type
    ]
    if incompatibles:
        detalle = "\n".join(
            f"  {nombre}: actual={actual}; requerido={requerido}"
            for nombre, actual, requerido in incompatibles
        )
        raise RuntimeError(
            "El índice tiene campos de tipo incompatible:\n"
            f"{detalle}\n"
            "Hay que recrear el índice con el primer cargador EXIF "
            "y volver a ejecutar este segundo cargador."
        )

    nuevos = [campo for campo in definidos if campo.name not in existentes]
    indice.fields.extend(nuevos)

    # Se mantiene el nombre de la configuración semántica.
    # La descripción es el campo de contenido del JSON maestro.
    indice.semantic_search = SemanticSearch(
        configurations=[
            SemanticConfiguration(
                name=SEMANTIC_CONFIG_NAME,
                prioritized_fields=SemanticPrioritizedFields(
                    content_fields=[SemanticField(field_name="descripcion")],
                ),
            ),
        ],
        default_configuration_name=SEMANTIC_CONFIG_NAME,
    )

    cliente_indices.create_or_update_index(indice)
    print(f"Índice actualizado: {INDEX_NAME}")
    print("Campos IA añadidos:", ", ".join(c.name for c in nuevos) or "ninguno")
    print(f"Configuración semántica: {SEMANTIC_CONFIG_NAME}")


# ============================================================
# CARGA Y VERIFICACIÓN
# ============================================================

def cargar_documentos(credencial, documentos):
    cliente = SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=INDEX_NAME,
        credential=credencial,
    )
    tam_lote = 100
    for inicio in range(0, len(documentos), tam_lote):
        lote = documentos[inicio:inicio + tam_lote]
        resultados = cliente.merge_documents(documents=lote)
        errores = [r for r in resultados if not r.succeeded]
        if errores:
            for error in errores:
                print(f"ERROR {error.key}: {error.error_message}")
            raise RuntimeError(f"Fallaron {len(errores)} documentos.")
        print(f"Actualizados {inicio + 1}-{inicio + len(lote)} de {len(documentos)}")
    return cliente


# ============================================================
# KNOWLEDGE SOURCE Y KNOWLEDGE BASE
# ============================================================


def crear_fuente_conocimiento(credencial):

    cliente_indices = SearchIndexClient(
        endpoint=SEARCH_ENDPOINT,
        credential=credencial,
    )

    fuente = SearchIndexKnowledgeSource(
        name=KNOWLEDGE_SOURCE_NAME,
        description=(
            "Fotografías de PyPhotoAI con metadatos EXIF, "
            "descripciones y clasificaciones generadas por IA."
        ),
        search_index_parameters=SearchIndexKnowledgeSourceParameters(
            search_index_name=INDEX_NAME,
            semantic_configuration_name=SEMANTIC_CONFIG_NAME,
        ),
    )

    cliente_indices.create_or_update_knowledge_source(
        knowledge_source=fuente
    )

    print(
        f"Fuente de conocimiento creada: "
        f"{KNOWLEDGE_SOURCE_NAME}"
    )


def crear_base_conocimiento(credencial):

    token = credencial.get_token(
        "https://search.azure.com/.default"
    ).token

    url = (
        f"{SEARCH_ENDPOINT}/knowledgebases/"
        f"{KNOWLEDGE_BASE_NAME}"
        "?api-version=2025-11-01-preview"
    )

    cuerpo = {
        "name": KNOWLEDGE_BASE_NAME,
        "description": (
            "Base de conocimiento para búsqueda semántica "
            "sobre fotografías catalogadas en PyPhotoAI."
        ),
        "retrievalInstructions": (
            "Recupera las fotografías más relevantes para la consulta "
            "del usuario utilizando la descripción y los metadatos "
            "disponibles en el índice.\n\n"
            "Incluye expresamente el campo nombre_imagen de cada "
            "fotografía recuperada, junto con su descripción y metadatos "
            "relevantes. Conserva su valor exacto y no lo sustituyas por "
            "el identificador técnico id.\n\n"
            "No inventes información que no figure en los documentos "
            "recuperados."
        ),
        "answerInstructions": "",
        "outputMode": "extractiveData",
        "knowledgeSources": [
            {
                "name": KNOWLEDGE_SOURCE_NAME
            }
        ],
        "models": [
            {
                "kind": "azureOpenAI",
                "azureOpenAIParameters": {
                    "resourceUri": (
                        "https://javierjardon-wus3-resource.openai.azure.com"
                    ),
                    "deploymentId": "gpt-4.1-mini",
                    "apiKey": AZURE_OPENAI_API_KEY,
                    "modelName": "gpt-4.1-mini",
                },
            }
        ],
        "retrievalReasoningEffort": {
            "kind": "low"
        },
    }

    datos = json.dumps(cuerpo).encode("utf-8")

    peticion = urllib.request.Request(
        url,
        data=datos,
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(peticion) as respuesta:
            respuesta.read()

    except urllib.error.HTTPError as error:
        detalle = error.read().decode("utf-8")
        raise RuntimeError(
            f"Error al crear Knowledge Base: "
            f"HTTP {error.code}: {detalle}"
        ) from error

    print(
        f"Base de conocimiento creada: "
        f"{KNOWLEDGE_BASE_NAME}"
    )

def main():
    with JSON_PATH.open("r", encoding="utf-8") as archivo:
        registros = json.load(archivo)

    documentos = [convertir_registro(registro) for registro in registros]
    print(f"JSON: {JSON_PATH}")
    print(f"Registros: {len(registros)}")
    print(f"Índice: {INDEX_NAME}")

    credencial = AzureCliCredential()
    preparar_indice(credencial)
    time.sleep(3)
    cliente = cargar_documentos(credencial, documentos)
    time.sleep(3)

    resultados = cliente.search(search_text="*", include_total_count=True, top=1)
    total = resultados.get_count()
    print(f"TOTAL DE DOCUMENTOS EN EL ÍNDICE: {total}")
    if total != len(documentos):
        raise RuntimeError(
            f"El JSON contiene {len(documentos)} fotos y el índice contiene {total}."
        )
    print("OK: una foto = un documento.")

    crear_fuente_conocimiento(credencial)
    crear_base_conocimiento(credencial)

    print("PRUEBA SEMÁNTICA: 'Javier montaña'")
    resultados = cliente.search(
        search_text="Javier montaña",
        query_type="semantic",
        semantic_configuration_name=SEMANTIC_CONFIG_NAME,
        select=[
            "nombre_imagen", "descripcion", "tema", "actividad",
            "entorno", "lugar", "personas_identificacion", "animales",
        ],
        top=5,
    )
    for foto in resultados:
        print("\n", foto.get("nombre_imagen"))
        print("Personas:", foto.get("personas_identificacion"))
        print("Entorno:", foto.get("entorno"))
        print("Lugar:", foto.get("lugar"))


if __name__ == "__main__":
    main()
