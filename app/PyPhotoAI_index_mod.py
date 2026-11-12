"""
PyPhotoAI - EXIF metadata loader for Azure AI Search.

Creates the pyphotoai-index Azure AI Search index and loads image metadata
from the PyPhotosAI.xlsx workbook.

The loader extracts image properties and EXIF metadata, converts them into
Azure AI Search compatible data types, and creates one document per image.

Main processing flow:

    PyPhotosAI.xlsx
        -> Excel reading
        -> image metadata extraction
        -> data type conversion
        -> technical identifier generation
        -> index creation
        -> batch document upload
        -> document count verification

The index includes image filenames, dates, calendar fields, dimensions,
file properties, camera information, exposure settings, and GPS coordinates.

Dates are converted to DateTimeOffset format. Calendar fields
(mes_numero, mes, dia) are derived from the image date.

Each document receives a stable technical identifier generated from
the original image filename using SHA-1. The original filename is
preserved in nombre_imagen.

The loader deletes and recreates the target index before uploading
documents in batches of 100.

This script must run before the AI metadata loader, which subsequently
completes the index with image descriptions, classification attributes,
and semantic search configuration.
"""


from pathlib import Path
import hashlib
import os
from datetime import datetime, date, time

import pandas as pd
from dotenv import load_dotenv

from azure.identity import AzureCliCredential
from azure.core.exceptions import ResourceNotFoundError

from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SimpleField,
    SearchFieldDataType,
)


# ------------------------------------------------------------
# CONFIGURACIÓN
# ------------------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

SEARCH_ENDPOINT = os.environ["AZURE_SEARCH_ENDPOINT"]
INDEX_NAME = os.environ["AZURE_SEARCH_INDEX"]

EXCEL_PATH = RAIZ / "datos" / "PyPhotosAI.xlsx"

KNOWLEDGE_BASE_NAME = "knowledgebase-pyphotoai"
KNOWLEDGE_SOURCE_NAME = "ks-pyphotoai-index"

MESES = {
    1: "enero",
    2: "febrero",
    3: "marzo",
    4: "abril",
    5: "mayo",
    6: "junio",
    7: "julio",
    8: "agosto",
    9: "septiembre",
    10: "octubre",
    11: "noviembre",
    12: "diciembre",
}


# ------------------------------------------------------------
# CONVERSIÓN DE DATOS
# ------------------------------------------------------------

def vacio(valor):
    return pd.isna(valor) or valor == ""


def texto(valor):
    if vacio(valor):
        return None
    return str(valor).strip()


def entero(valor):
    if vacio(valor):
        return None
    return int(valor)


def decimal(valor):
    if vacio(valor):
        return None
    return float(valor)


def fecha_azure(valor):
    """
    Convierte la fecha de Excel al formato DateTimeOffset
    requerido por Azure AI Search.
    """

    if vacio(valor):
        return None

    if isinstance(valor, pd.Timestamp):
        dt = valor.to_pydatetime()

    elif isinstance(valor, datetime):
        dt = valor

    elif isinstance(valor, date):
        dt = datetime(
            valor.year,
            valor.month,
            valor.day,
        )

    else:
        dt = pd.to_datetime(
            valor,
            dayfirst=True,
        ).to_pydatetime()

    return dt.strftime("%Y-%m-%dT00:00:00Z")


def hora_texto(valor):
    """
    Devuelve HH:MM:SS evitando el problema de 01/01/1900.
    """

    if vacio(valor):
        return None

    if isinstance(valor, time):
        return valor.strftime("%H:%M:%S")

    if isinstance(valor, pd.Timestamp):
        return valor.strftime("%H:%M:%S")

    if isinstance(valor, datetime):
        return valor.strftime("%H:%M:%S")

    texto_hora = str(valor).strip()

    if ":" in texto_hora:
        partes = texto_hora.split(":")
        if len(partes) >= 2:
            try:
                hh = int(partes[0])
                mm = int(partes[1])
                ss = int(float(partes[2])) if len(partes) > 2 else 0
                return f"{hh:02d}:{mm:02d}:{ss:02d}"
            except ValueError:
                pass

    return texto_hora


def crear_id(nombre_imagen):
    """
    Clave técnica interna de Azure.
    El nombre real de la foto se conserva intacto
    en nombre_imagen.
    """

    digest = hashlib.sha1(
        nombre_imagen.encode("utf-8")
    ).hexdigest()

    return f"img_{digest}"


# ------------------------------------------------------------
# DEFINICIÓN DEL ÍNDICE
# ------------------------------------------------------------

def crear_indice(credencial):

    cliente_indices = SearchIndexClient(
        endpoint=SEARCH_ENDPOINT,
        credential=credencial,
    )

    # --------------------------------------------------------
    # ELIMINACIÓN DE DEPENDENCIAS
    # --------------------------------------------------------

    try:
        cliente_indices.delete_knowledge_base(
            KNOWLEDGE_BASE_NAME
        )
        print(
            f"Base de conocimiento eliminada: "
            f"{KNOWLEDGE_BASE_NAME}"
        )
    except ResourceNotFoundError:
        pass

    try:
        cliente_indices.delete_knowledge_source(
            KNOWLEDGE_SOURCE_NAME
        )
        print(
            f"Fuente de conocimiento eliminada: "
            f"{KNOWLEDGE_SOURCE_NAME}"
        )
    except ResourceNotFoundError:
        pass

    try:
        cliente_indices.delete_index(
            INDEX_NAME
        )
        print(
            f"Índice anterior eliminado: "
            f"{INDEX_NAME}"
        )
    except ResourceNotFoundError:
        pass

    # --------------------------------------------------------
    # CAMPOS DEL ÍNDICE
    # --------------------------------------------------------

    campos = [

        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="nombre_imagen",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="fecha",
            type=SearchFieldDataType.DateTimeOffset,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="mes_numero",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="mes",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="dia",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="hora",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="ancho",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="alto",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="tamano",
            type=SearchFieldDataType.Int64,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="orientacion",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="formato",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="fabricante",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="modelo",
            type=SearchFieldDataType.String,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="ISO",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="apertura",
            type=SearchFieldDataType.Double,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="exposicion",
            type=SearchFieldDataType.String,
            filterable=True,
            retrievable=True,
        ),

        SimpleField(
            name="focal",
            type=SearchFieldDataType.Double,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="GPS_lon",
            type=SearchFieldDataType.Double,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),

        SimpleField(
            name="GPS_lat",
            type=SearchFieldDataType.Double,
            filterable=True,
            sortable=True,
            retrievable=True,
        ),
    ]

    indice = SearchIndex(
        name=INDEX_NAME,
        fields=campos,
    )

    cliente_indices.create_index(indice)

    print(f"Índice creado: {INDEX_NAME}")


# ------------------------------------------------------------
# LECTURA DEL EXCEL
# ------------------------------------------------------------

def leer_documentos():

    df = pd.read_excel(
        EXCEL_PATH,
        sheet_name="imagenes",
        header=3,
        engine="openpyxl",
    )

    documentos = []

    for _, fila in df.iterrows():

        nombre = texto(fila.get("nombre_imagen"))

        if not nombre:
            continue

        fecha = fecha_azure(fila.get("fecha"))

        mes_numero = int(fecha[5:7]) if fecha else None
        dia = int(fecha[8:10]) if fecha else None
        mes = MESES[mes_numero] if mes_numero else None

        documento = {
            "id": crear_id(nombre),

            "nombre_imagen": nombre,

            "fecha": fecha,
            "mes_numero": mes_numero,
            "mes": mes,
            "dia": dia,
            "hora": hora_texto(fila.get("hora")),

            "ancho": entero(fila.get("ancho")),
            "alto": entero(fila.get("alto")),
            "tamano": entero(fila.get("tamano")),
            "orientacion": entero(fila.get("orientacion")),

            "formato": texto(fila.get("formato")),
            "fabricante": texto(fila.get("fabricante")),
            "modelo": texto(fila.get("modelo")),

            "ISO": entero(fila.get("ISO")),
            "apertura": decimal(fila.get("apertura")),
            "exposicion": texto(fila.get("exposicion")),
            "focal": decimal(fila.get("focal")),

            "GPS_lon": decimal(fila.get("GPS_lon")),
            "GPS_lat": decimal(fila.get("GPS_lat")),
        }

        documentos.append(documento)

    return documentos


# ------------------------------------------------------------
# CARGA
# ------------------------------------------------------------

def cargar_documentos(credencial, documentos):

    cliente = SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=INDEX_NAME,
        credential=credencial,
    )

    TAM_LOTE = 100

    for inicio in range(
        0,
        len(documentos),
        TAM_LOTE,
    ):

        lote = documentos[
            inicio:inicio + TAM_LOTE
        ]

        resultados = cliente.upload_documents(
            documents=lote
        )

        fallos = [
            r
            for r in resultados
            if not r.succeeded
        ]

        if fallos:

            for fallo in fallos:
                print(
                    f"ERROR {fallo.key}: "
                    f"{fallo.error_message}"
                )

            raise RuntimeError(
                f"Fallaron {len(fallos)} documentos."
            )

        print(
            f"Cargados "
            f"{inicio + 1}-"
            f"{inicio + len(lote)} "
            f"de {len(documentos)}"
        )

    return cliente


# ------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ------------------------------------------------------------

def main():

    credencial = AzureCliCredential()

    documentos = leer_documentos()

    print(f"Excel: {EXCEL_PATH}")
    print(f"Fotografías preparadas: {len(documentos)}")

    crear_indice(
        credencial
    )

    cliente = cargar_documentos(
        credencial,
        documentos,
    )

    # --------------------------------------------------------
    # VERIFICACIÓN
    # --------------------------------------------------------

    resultados = cliente.search(
        search_text="*",
        include_total_count=True,
        top=1,
    )

    total = resultados.get_count()

    print()
    print(f"TOTAL EN EL ÍNDICE: {total}")

    if total == len(documentos):
        print("OK: una foto = un documento.")
    else:
        print(
            f"ERROR: había {len(documentos)} fotos "
            f"y Azure devuelve {total}."
        )


if __name__ == "__main__":
    main()