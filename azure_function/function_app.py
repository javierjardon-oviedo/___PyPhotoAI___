"""
PyPhotoAI - Azure Function for structured photo queries.

Provides an HTTP endpoint for querying the pyphotoai-index
Azure AI Search index using structured filters and textual search.

The function supports all 35 fields defined in the index, including
EXIF metadata, calendar fields, image descriptions, and AI-generated
classification attributes.

Main processing flow:

    HTTP POST request
        -> JSON validation
        -> structured filter construction
        -> Azure AI Search query
        -> complete document retrieval
        -> JSON response

Exact filters and field-specific full-text searches are combined using AND.
Multiple alternatives within the same field are combined using OR.

Date queries support individual dates and inclusive date intervals.
Numeric fields and identified persons use exact equality. Open-vocabulary
fields use Azure AI Search full-text matching, without requiring a fixed catalog.

The response includes the total number of matching photographs,
their original filenames, and all retrievable fields for each document.

Authentication uses the Function key for HTTP access and
DefaultAzureCredential for Azure AI Search.
"""

import json
import math
import os

from datetime import date, datetime, timedelta

import azure.functions as func
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient


app = func.FunctionApp()


# ============================================================
# CONFIGURACIÓN
# ============================================================

INDEX_NAME = os.environ["AZURE_SEARCH_INDEX"]


# ============================================================
# CAMPOS DEL ÍNDICE
# ============================================================

CAMPOS_INDICE = [
    "id",
    "nombre_imagen",
    "fecha",
    "mes_numero",
    "mes",
    "dia",
    "hora",
    "ancho",
    "alto",
    "tamano",
    "orientacion",
    "formato",
    "fabricante",
    "modelo",
    "ISO",
    "apertura",
    "exposicion",
    "focal",
    "GPS_lon",
    "GPS_lat",
    "descripcion",
    "tema",
    "actividad",
    "objetos",
    "entorno",
    "lugar",
    "momento_periodo_dia",
    "momento_estacion",
    "momento_meteorologia",
    "personas_cantidad",
    "personas_grupos_edad",
    "personas_sexo_aparente",
    "personas_identificacion",
    "personas_identificacion_completa",
    "animales",
]


# ============================================================
# TIPOS DE CAMPOS
# ============================================================

# Campos abiertos: la búsqueda se realiza sobre palabras y frases,
# no mediante igualdad de toda la cadena.
CAMPOS_BUSQUEDA = {
    "tema",
    "actividad",
    "objetos",
    "lugar",
    "momento_meteorologia",
    "animales",
}

# Colecciones con valores que seguimos tratando como coincidencias exactas.
CAMPOS_COLECCION = {
    "personas_grupos_edad",
    "personas_sexo_aparente",
    "personas_identificacion",
}


CAMPOS_ENTEROS = {
    "mes_numero",
    "dia",
    "ancho",
    "alto",
    "tamano",
    "orientacion",
    "ISO",
    "personas_cantidad",
    "personas_identificacion_completa",
}


CAMPOS_DECIMALES = {
    "apertura",
    "focal",
    "GPS_lon",
    "GPS_lat",
}


CAMPOS_TEXTO = {
    "id",
    "nombre_imagen",
    "mes",
    "hora",
    "formato",
    "fabricante",
    "modelo",
    "exposicion",
    "entorno",
    "momento_periodo_dia",
    "momento_estacion",
}


# ============================================================
# ALIAS
# ============================================================

ALIAS = {
    "persona": "personas_identificacion",
}


# ============================================================
# VALIDACIÓN DE VALORES
# ============================================================

def validar_valor(campo, valor):
    """Valida el valor según el tipo definido en el índice."""

    if campo in CAMPOS_ENTEROS:

        if isinstance(valor, bool) or not isinstance(valor, int):
            raise ValueError(
                f"{campo} debe contener un número entero."
            )

        return valor

    if campo in CAMPOS_DECIMALES:

        if isinstance(valor, bool) or not isinstance(
            valor, (int, float)
        ):
            raise ValueError(
                f"{campo} debe contener un número."
            )

        if not math.isfinite(valor):
            raise ValueError(
                f"{campo} no admite valores infinitos o NaN."
            )

        return valor

    if campo in CAMPOS_TEXTO:

        if not isinstance(valor, str):
            raise ValueError(
                f"{campo} debe contener texto."
            )

        return valor

    raise ValueError(
        f"Tipo de campo no reconocido: {campo}"
    )


def literal_odata(valor):
    """Convierte un valor Python en un literal OData."""

    if isinstance(valor, str):

        valor = valor.replace("'", "''")

        return f"'{valor}'"

    if isinstance(valor, bool):

        return "true" if valor else "false"

    if isinstance(valor, (int, float)):

        if not math.isfinite(valor):
            raise ValueError(
                "No se admiten números infinitos o NaN."
            )

        return str(valor)

    raise ValueError(
        "Tipo de valor no admitido."
    )


def expresion_busqueda(campo, valor):
    """Busca una palabra o frase en un campo searchable del índice.

    Las comillas obligan a interpretar el texto como una frase literal,
    evitando que operadores introducidos por el usuario alteren la consulta.
    El analizador del campo sigue procesando sus palabras.
    """
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"{campo} debe contener texto no vacío.")

    frase = valor.strip().replace("\\", "\\\\").replace('"', '\\"')
    consulta = literal_odata(f'"{frase}"')
    return f"search.ismatch({consulta}, '{campo}', 'simple', 'all')"


# ============================================================
# FECHAS
# ============================================================

def validar_fecha(valor):
    """Valida una fecha en formato AAAA-MM-DD."""

    if not isinstance(valor, str):
        raise ValueError(
            "Las fechas deben indicarse como AAAA-MM-DD."
        )

    try:

        return date.fromisoformat(valor)

    except ValueError:

        raise ValueError(
            f"Fecha incorrecta: {valor}. Utiliza AAAA-MM-DD."
        )


def fecha_odata(valor):
    """Devuelve el comienzo del día en formato DateTimeOffset."""

    fecha = validar_fecha(valor)

    return fecha.strftime("%Y-%m-%dT00:00:00Z")


def dia_siguiente_odata(valor):
    """Devuelve el comienzo del día siguiente."""

    fecha = validar_fecha(valor) + timedelta(days=1)

    return fecha.strftime("%Y-%m-%dT00:00:00Z")


# ============================================================
# CONSTRUCCIÓN DE FILTROS
# ============================================================

def construir_filtros(datos):
    """Construye una expresión OData con filtros combinados."""

    datos = dict(datos)

    filtros = []

    # --------------------------------------------------------
    # ALIAS DE PERSONAS
    # --------------------------------------------------------

    for alias, campo_real in ALIAS.items():

        if alias not in datos:
            continue

        if campo_real in datos:
            raise ValueError(
                f"Utiliza {alias} o {campo_real}, no ambos."
            )

        datos[campo_real] = datos.pop(alias)

    # --------------------------------------------------------
    # FECHAS
    # --------------------------------------------------------

    fecha = datos.pop("fecha", None)

    fecha_desde = datos.pop("fecha_desde", None)

    fecha_hasta = datos.pop("fecha_hasta", None)

    if fecha is not None:

        if fecha_desde is not None or fecha_hasta is not None:
            raise ValueError(
                "No combines fecha con fecha_desde o fecha_hasta."
            )

        filtros.append(
            f"fecha ge {fecha_odata(fecha)}"
        )

        filtros.append(
            f"fecha lt {dia_siguiente_odata(fecha)}"
        )

    else:

        if fecha_desde is not None:

            filtros.append(
                f"fecha ge {fecha_odata(fecha_desde)}"
            )

        if fecha_hasta is not None:

            filtros.append(
                f"fecha lt {dia_siguiente_odata(fecha_hasta)}"
            )

        if fecha_desde is not None and fecha_hasta is not None:

            if validar_fecha(fecha_desde) > validar_fecha(fecha_hasta):
                raise ValueError(
                    "fecha_desde no puede ser posterior a fecha_hasta."
                )

    # --------------------------------------------------------
    # BÚSQUEDA TEXTUAL EN CAMPOS ABIERTOS
    # --------------------------------------------------------

    for campo in CAMPOS_BUSQUEDA:
        if campo not in datos:
            continue

        valor = datos.pop(campo)
        if valor is None or valor == "":
            continue

        valores = valor if isinstance(valor, list) else [valor]
        if not valores:
            continue

        # Alternativas en el mismo campo: OR; campos diferentes: AND.
        condiciones = [expresion_busqueda(campo, v) for v in valores]
        filtros.append("(" + " or ".join(condiciones) + ")")

    # --------------------------------------------------------
    # CAMPOS DE TIPO COLECCIÓN CON COINCIDENCIA EXACTA
    # --------------------------------------------------------

    for campo in CAMPOS_COLECCION:

        if campo not in datos:
            continue

        valor = datos.pop(campo)

        if valor is None or valor == "":
            continue

        valores = (
            valor if isinstance(valor, list) else [valor]
        )

        if not valores:
            continue

        condiciones = []

        for elemento in valores:

            if not isinstance(elemento, str):
                raise ValueError(
                    f"{campo} debe contener texto."
                )

            condiciones.append(
                f"{campo}/any(v: v eq {literal_odata(elemento)})"
            )

        filtros.append(
            "(" + " or ".join(condiciones) + ")"
        )

    # --------------------------------------------------------
    # CAMPOS SIMPLES
    # --------------------------------------------------------

    campos_simples = (
        CAMPOS_TEXTO
        | CAMPOS_ENTEROS
        | CAMPOS_DECIMALES
    )

    for campo in campos_simples:

        if campo not in datos:
            continue

        valor = datos.pop(campo)

        if valor is None or valor == "":
            continue

        valor = validar_valor(campo, valor)

        filtros.append(
            f"{campo} eq {literal_odata(valor)}"
        )

    # --------------------------------------------------------
    # PARÁMETROS DESCONOCIDOS
    # --------------------------------------------------------

    if datos:

        raise ValueError(
            "Parámetros no reconocidos: "
            + ", ".join(sorted(datos.keys()))
        )

    return " and ".join(filtros) if filtros else None


# ============================================================
# SERIALIZACIÓN
# ============================================================

def serializar_fecha(valor):
    """Convierte fechas de Azure en texto JSON."""

    if isinstance(valor, (datetime, date)):

        return valor.isoformat()

    raise TypeError(
        f"Tipo no serializable: {type(valor).__name__}"
    )


# ============================================================
# AZURE FUNCTION
# ============================================================

@app.route(
    route="consultar_fotos",
    methods=["POST"],
    auth_level=func.AuthLevel.FUNCTION
)
def consultar_fotos(req: func.HttpRequest) -> func.HttpResponse:

    try:

        # ----------------------------------------------------
        # LEER PETICIÓN
        # ----------------------------------------------------

        datos = req.get_json()

        if not isinstance(datos, dict):

            raise ValueError(
                "El cuerpo de la petición debe ser un objeto JSON."
            )

        datos = dict(datos)

        # ----------------------------------------------------
        # BÚSQUEDA TEXTUAL
        # ----------------------------------------------------

        texto = datos.pop("texto", None)

        descripcion = datos.pop("descripcion", None)

        if texto is not None and descripcion is not None:

            raise ValueError(
                "Utiliza texto o descripcion, no ambos."
            )

        if descripcion is not None:

            texto = descripcion

        if texto is not None:

            if not isinstance(texto, str):

                raise ValueError(
                    "El parámetro texto debe contener texto."
                )

            texto = texto.strip() or None

        # ----------------------------------------------------
        # FILTROS ESTRUCTURADOS
        # ----------------------------------------------------

        filtro = construir_filtros(datos)

        # ----------------------------------------------------
        # CONEXIÓN CON AZURE AI SEARCH
        # ----------------------------------------------------

        cliente = SearchClient(
            endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
            index_name=INDEX_NAME,
            credential=DefaultAzureCredential()
        )

        # ----------------------------------------------------
        # CONSULTA
        # ----------------------------------------------------

        resultados = cliente.search(

            search_text=texto if texto else "*",

            search_fields=(
                ["descripcion"] if texto else None
            ),

            filter=filtro,

            select=CAMPOS_INDICE,

            include_total_count=True,
        )

        # ----------------------------------------------------
        # RECUPERAR DOCUMENTOS COMPLETOS
        # ----------------------------------------------------

        documentos = []

        for resultado in resultados:

            documento = {
                campo: resultado.get(campo)
                for campo in CAMPOS_INDICE
            }

            documentos.append(documento)

        # ----------------------------------------------------
        # ORDENAR POR NOMBRE REAL
        # ----------------------------------------------------

        documentos.sort(
            key=lambda doc: doc.get("nombre_imagen") or ""
        )

        nombres = [
            documento["nombre_imagen"]
            for documento in documentos
        ]

        # ----------------------------------------------------
        # RESPUESTA
        # ----------------------------------------------------

        respuesta = {
            "total": len(documentos),
            "nombre_imagen": nombres,
            "resultados": documentos,
        }

        return func.HttpResponse(

            json.dumps(
                respuesta,
                ensure_ascii=False,
                default=serializar_fecha
            ),

            mimetype="application/json",

            status_code=200
        )

    # ========================================================
    # ERRORES DE VALIDACIÓN
    # ========================================================

    except ValueError as error:

        return func.HttpResponse(

            json.dumps(
                {"error": str(error)},
                ensure_ascii=False
            ),

            mimetype="application/json",

            status_code=400
        )

    # ========================================================
    # OTROS ERRORES
    # ========================================================

    except Exception as error:

        return func.HttpResponse(

            json.dumps(
                {"error": str(error)},
                ensure_ascii=False
            ),

            mimetype="application/json",

            status_code=500
        )