"""
PyPhotoAI application.

Streamlit application for local photo ingestion, EXIF extraction, thumbnail
generation, AI-assisted image documentation, and persistence of descriptive
metadata in Excel.

The application uses Azure AI Foundry for image analysis and Azure Blob
Storage as temporary transport storage. Images are uploaded to a private
container, exposed through short-lived user-delegation SAS URLs, processed by
the configured Foundry agent, persisted locally, and removed from Blob Storage
after successful completion.

Main processing flow:
    original image
        -> EXIF extraction
        -> reduced JPEG generation
        -> temporary Blob upload
        -> SAS generation
        -> Azure AI Foundry agent
        -> Excel persistence
        -> temporary Blob deletion

The implementation favors batch-oriented I/O: Excel workbooks, Azure clients,
credentials, and delegation keys are reused within each processing batch to
reduce latency and unnecessary network or filesystem operations.
"""

from pathlib import Path
import streamlit as st
import pandas as pd
from PIL import Image, ImageOps, ExifTags
from openpyxl import load_workbook
from fnmatch import fnmatch
from PyPhotoAI_index_mod import main as recrear_indice
from PyPhotoAI_knowledgebase_mod import main as completar_indice


# Application paths and processing constants
RAIZ = Path(__file__).resolve().parent.parent
ORIGINALES = RAIZ / "imagenes" / "originales" / "pendientes"
REDUCIDAS = RAIZ / "imagenes" / "reducidas" / "pendientes"
REDUCIDAS_PROCESADAS = RAIZ / "imagenes" / "reducidas" / "procesadas"
EXCEL = RAIZ / "datos" / "PyPhotosAI.xlsx"
SALIDA_RAG = RAIZ / "datos" / "rag_fotos.json"

EXTENSIONES = {".jpg", ".jpeg", ".png"}
LADO_MAYOR = 1024
CALIDAD_JPEG = 82


# Image preparation and EXIF processing

def crear_miniatura(origen: Path, destino: Path) -> tuple[int, int]:
    """Create a reduced JPEG copy suitable for preview and AI processing.

    Args:
        origen: Source image path.
        destino: Destination path for the reduced JPEG.

    Returns:
        Final image dimensions as ``(width, height)``.
    """
    with Image.open(origen) as imagen:
        imagen = ImageOps.exif_transpose(imagen)
        imagen.thumbnail(
            (LADO_MAYOR, LADO_MAYOR),
            Image.Resampling.LANCZOS,
        )

        if imagen.mode != "RGB":
            imagen = imagen.convert("RGB")

        destino.parent.mkdir(parents=True, exist_ok=True)
        imagen.save(
            destino,
            format="JPEG",
            quality=CALIDAD_JPEG,
            optimize=True,
        )

        return imagen.size

def leer_exif(ruta: Path) -> dict:
    """Return raw EXIF entries using human-readable tag names."""
    with Image.open(ruta) as imagen:
        return {
            ExifTags.TAGS.get(codigo, str(codigo)): str(valor)
            for codigo, valor in imagen.getexif().items()
        }

def coordenada_decimal(valores, referencia):
    """Convert EXIF GPS coordinates to signed decimal degrees."""
    if not valores or referencia not in ("N", "S", "E", "W"):
        return None

    grados, minutos, segundos = [float(valor) for valor in valores]
    coordenada = grados + minutos / 60 + segundos / 3600

    if referencia in ("S", "W"):
        coordenada = -coordenada

    return coordenada

def formatear_exposicion(valor):
    """Format an exposure value using photographic shutter-speed notation."""
    if valor is None:
        return None

    segundos = float(valor)

    if 0 < segundos < 1:
        return f"1/{round(1 / segundos)}"

    return f"{segundos:g}"

def crear_fila_exif(ruta: Path) -> dict:
    """Build the normalized Excel metadata row for one image."""
    with Image.open(ruta) as imagen:
        exif = imagen.getexif()
        fotografia = exif.get_ifd(34665) if 34665 in exif else {}
        gps = exif.get_ifd(34853) if 34853 in exif else {}

        fecha_hora = fotografia.get(36867) or exif.get(306)
        fecha = None
        hora = None

        if fecha_hora:
            momento = pd.to_datetime(
                fecha_hora,
                format="%Y:%m:%d %H:%M:%S",
            )
            fecha = momento.date()
            hora = momento.time()

        referencia_lat = gps.get(1)
        referencia_lon = gps.get(3)

        if isinstance(referencia_lat, bytes):
            referencia_lat = referencia_lat.decode()

        if isinstance(referencia_lon, bytes):
            referencia_lon = referencia_lon.decode()

        gps_lon = coordenada_decimal(gps.get(4), referencia_lon)
        gps_lat = coordenada_decimal(gps.get(2), referencia_lat)

        if gps_lon is None or gps_lat is None:
            gps_lon = None
            gps_lat = None

        return {
            "nombre_imagen": ruta.name,
            "fecha": fecha,
            "hora": hora,
            "ancho": imagen.width,
            "alto": imagen.height,
            "tamano": ruta.stat().st_size,
            "orientacion": exif.get(274, 1),
            "formato": imagen.format,
            "fabricante": exif.get(271),
            "modelo": exif.get(272),
            "ISO": fotografia.get(34855),
            "apertura": (
                float(fotografia.get(33437))
                if fotografia.get(33437) is not None
                else None
            ),
            "exposicion": formatear_exposicion(
                fotografia.get(33434)
            ),
            "focal": (
                float(fotografia.get(37386))
                if fotografia.get(37386) is not None
                else None
            ),
            "GPS_lon": gps_lon,
            "GPS_lat": gps_lat,
            "descripcion": None,
        }

def guardar_filas_excel(filas: list[dict]):
    """Persist a batch of image metadata rows using a single workbook save."""
    if not filas:
        return

    libro = load_workbook(EXCEL)

    try:
        hoja = libro["imagenes"]

        fila_cabecera = 4
        columnas = {
            celda.value: celda.column
            for celda in hoja[fila_cabecera]
            if celda.value
        }

        columna_nombre = columnas["nombre_imagen"]
        primera_fila_datos = fila_cabecera + 1

        filas_por_nombre = {}
        filas_vacias = []

        for numero_fila in range(
            primera_fila_datos,
            hoja.max_row + 1,
        ):
            nombre = hoja.cell(
                numero_fila,
                columna_nombre,
            ).value

            if nombre is None:
                filas_vacias.append(numero_fila)
            else:
                filas_por_nombre[str(nombre)] = numero_fila

        siguiente_fila = max(
            primera_fila_datos,
            hoja.max_row + 1,
        )

        for fila in filas:
            nombre = fila["nombre_imagen"]

            if nombre in filas_por_nombre:
                fila_destino = filas_por_nombre[nombre]
            elif filas_vacias:
                fila_destino = filas_vacias.pop(0)
                filas_por_nombre[nombre] = fila_destino
            else:
                fila_destino = siguiente_fila
                siguiente_fila += 1
                filas_por_nombre[nombre] = fila_destino

            for campo, valor in fila.items():
                if campo in columnas:
                    hoja.cell(
                        fila_destino,
                        columnas[campo],
                    ).value = valor

        libro.save(EXCEL)

    finally:
        libro.close()
    
# Streamlit application setup

st.set_page_config(
    page_title="PyPhotoAI - Documentar",
    page_icon="📷",
    layout="wide",
)

st.title("PyPhotoAI - Documentar")


seccion = st.segmented_control(
    "Sección",
    [
        "Crear Miniaturas / EXIF",
        "Describir Imágenes",
        "Añadir Personas",
        "Modificar procesadas",
        "Generar JSON RAG",
    ],
    default="Crear Miniaturas / EXIF",
    selection_mode="single",
    required=True,
    width="stretch",
    key="seccion_documentar",
    label_visibility="collapsed",
)


# ============================================================
# PESTAÑA: CREAR MINIATURAS / EXIF
# ============================================================

@st.cache_data(show_spinner=False)
def cargar_tabla_excel(
    ruta_excel: str,
    marca_modificacion: int,
) -> pd.DataFrame:
    """Load the image catalog used by the Streamlit interface.

    ``marca_modificacion`` participates in the cache key so the cached
    DataFrame is invalidated whenever the workbook changes on disk.
    """
    tabla = (
        pd.read_excel(
            ruta_excel,
            sheet_name="imagenes",
            header=3,
        )
        .dropna(axis=0, how="all")
    )

    return tabla.loc[
        :,
        ~tabla.columns.astype(str).str.startswith("Unnamed:"),
    ]


tabla_excel = cargar_tabla_excel(
    str(EXCEL),
    EXCEL.stat().st_mtime_ns,
)


if seccion == "Crear Miniaturas / EXIF":
    st.subheader("Creación de miniaturas y extracción de información EXIF")

    with st.expander(f"Contenido actual de Excel ({len(tabla_excel)})"):
        tabla_excel["fecha"] = pd.to_datetime(tabla_excel["fecha"]).dt.date

        st.dataframe(
            tabla_excel,
            use_container_width=True,
            hide_index=True,
            column_config={
                "fecha": st.column_config.DateColumn(
                    "fecha",
                    format="DD/MM/YYYY",
                )
            },
        )
  
    def crear_comparacion_escala(
        origen: Path,
        miniatura: Path,
        lado_contenedor: int = 1024,
    ) -> tuple[Image.Image, Image.Image]:
        """Create equally scaled canvases for visual comparison of two images."""

        with Image.open(origen) as imagen_original:
            imagen_original = ImageOps.exif_transpose(imagen_original).convert("RGB")

            escala = lado_contenedor / max(imagen_original.size)

            tamaño_original = (
                round(imagen_original.width * escala),
                round(imagen_original.height * escala),
            )

            original_visible = imagen_original.resize(
                tamaño_original,
                Image.Resampling.LANCZOS,
            )

        with Image.open(miniatura) as imagen_mini:
            imagen_mini = imagen_mini.convert("RGB")

            tamaño_mini = (
                round(imagen_mini.width * escala),
                round(imagen_mini.height * escala),
            )

            mini_visible = imagen_mini.resize(
                tamaño_mini,
                Image.Resampling.LANCZOS,
            )

        lienzo_original = Image.new(
            "RGB",
            (lado_contenedor, lado_contenedor),
            color=(240, 240, 240),
        )

        lienzo_mini = Image.new(
            "RGB",
            (lado_contenedor, lado_contenedor),
            color=(240, 240, 240),
        )

        lienzo_original.paste(original_visible, (0, 0))
        lienzo_mini.paste(mini_visible, (0, 0))

        return lienzo_original, lienzo_mini

    @st.cache_data(show_spinner=False)
    def preparar_vista_previa(ruta: Path, lado_mayor: int = 180) -> Image.Image:
        """Create and cache an in-memory preview for Streamlit image strips."""
        with Image.open(ruta) as imagen:
            imagen = ImageOps.exif_transpose(imagen).convert("RGB")
            imagen.thumbnail(
                (lado_mayor, lado_mayor),
                Image.Resampling.LANCZOS,
            )
            return imagen.copy()

    imagenes = sorted(
        archivo
        for archivo in ORIGINALES.iterdir()
        if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES
    )

    nombres_registrados = set(
        tabla_excel["nombre_imagen"].dropna().astype(str)
    )

    imagenes_disponibles = [
        imagen
        for imagen in imagenes
        if imagen.name not in nombres_registrados
    ]

    st.write("Selecciona las imágenes que quieras procesar")

    if st.button(
        "Seleccionar todas",
        key="seleccionar_todas_originales",
        disabled=not imagenes_disponibles,
    ):
        for imagen in imagenes_disponibles:
            st.session_state[f"seleccionar_{imagen.name}"] = True

    seleccionadas = []

    with st.container(height=260, horizontal=True):
        for imagen in imagenes_disponibles:
            vista = preparar_vista_previa(imagen)

            with st.container(width=180):
                st.image(
                    vista,
                    width=160,
                    caption=imagen.name,
                )

                if st.checkbox(
                    "Seleccionar",
                    key=f"seleccionar_{imagen.name}",
                ):
                    seleccionadas.append(imagen)

    filas_exif = [
        crear_fila_exif(imagen)
        for imagen in seleccionadas
    ]

    filas_exif_por_nombre = {
        fila["nombre_imagen"]: fila
        for fila in filas_exif
    }

    with st.expander(f"Filas preparadas para Excel ({len(filas_exif)})"):
        tabla_previa = pd.DataFrame(
            filas_exif,
            columns=tabla_excel.columns,
        )

        st.dataframe(
            tabla_previa,
            use_container_width=True,
            hide_index=True,
            column_config={
                "fecha": st.column_config.DateColumn(
                    "fecha",
                    format="DD/MM/YYYY",
                )
            },
        )

    st.write(
        f"Imágenes pendientes: "
        f"{len(imagenes_disponibles) - len(seleccionadas)}"
    )

    if st.button("Crear miniaturas", disabled=not seleccionadas):
        progreso = st.progress(0)
        resultados = []

        for posicion, origen in enumerate(seleccionadas, start=1):
            destino = REDUCIDAS / f"mini-{origen.stem}.jpg"
            dimensiones = crear_miniatura(origen, destino)
            resultados.append((origen, destino, dimensiones))
            progreso.progress(posicion / len(seleccionadas))

        guardar_filas_excel(
            [
                filas_exif_por_nombre[origen.name]
                for origen in seleccionadas
            ]
        )

        st.rerun()

    miniaturas_existentes = sorted(
        REDUCIDAS.glob("mini-*.jpg")
    )

    with st.expander(
        f"Miniaturas procesadas ({len(miniaturas_existentes)})"
    ):
        with st.container(
            height=220,
            horizontal=True,
        ):
            for miniatura in miniaturas_existentes:
                st.image(
                    miniatura,
                    width=140,
                    caption=miniatura.name,
                )


# Azure AI Foundry and Blob Storage integration

import os
import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.storage.blob import (
    BlobServiceClient,
    BlobSasPermissions,
    generate_blob_sas,
)


load_dotenv(RAIZ / ".env")

CUENTA_BLOB = "almacenamientowus3"
CONTENEDOR_BLOB = "pyphotoai"
URL_CUENTA_BLOB = f"https://{CUENTA_BLOB}.blob.core.windows.net"


def subir_y_generar_sas(
    ruta: Path,
    servicio_blob: BlobServiceClient,
    clave_delegacion,
) -> tuple[str, str]:
    """Upload an image and return a short-lived read-only SAS URL.

    The Blob client and user-delegation key are supplied by the caller and
    reused across the batch to avoid repeated authentication and control-plane
    requests.
    """
    nombre_blob = ruta.name

    blob = servicio_blob.get_blob_client(
        container=CONTENEDOR_BLOB,
        blob=nombre_blob,
    )

    with ruta.open("rb") as archivo:
        blob.upload_blob(
            archivo,
            overwrite=True,
        )

    ahora = datetime.now(timezone.utc)
    caducidad = ahora + timedelta(minutes=15)

    sas = generate_blob_sas(
        account_name=CUENTA_BLOB,
        container_name=CONTENEDOR_BLOB,
        blob_name=nombre_blob,
        user_delegation_key=clave_delegacion,
        permission=BlobSasPermissions(read=True),
        start=ahora - timedelta(minutes=1),
        expiry=caducidad,
    )

    return nombre_blob, f"{blob.url}?{sas}"


def borrar_blob(
    nombre_blob: str,
    servicio_blob: BlobServiceClient,
):
    """Delete a temporary image blob after successful processing."""
    blob = servicio_blob.get_blob_client(
        container=CONTENEDOR_BLOB,
        blob=nombre_blob,
    )

    blob.delete_blob()


def documentar_imagen(
    url: str,
    cliente,
) -> dict:
    """Send an image URL to the Foundry agent and validate its JSON response."""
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
        raise ValueError("La respuesta no es un objeto JSON.")

    if not isinstance(datos.get("descripcion"), str):
        raise ValueError("La respuesta no contiene una descripción válida.")

    return datos


def preparar_parametros(nombre: str, datos: dict) -> list:
    """Flatten the agent response into rows for the ``parametros`` worksheet."""
    filas = []

    def agregar(atributo, subcategoria, valor):
        if valor is not None and valor != "":
            if not isinstance(valor, (str, int, float, bool)):
                raise ValueError(
                    f"Valor no válido para {atributo}/{subcategoria}."
                )
            filas.append((nombre, atributo, subcategoria, valor))

    for atributo in ("tema", "actividad", "objetos"):
        valores = datos[atributo]
        if not isinstance(valores, list):
            raise ValueError(f"{atributo} debe ser una lista.")

        for valor in valores:
            agregar(atributo, None, valor)

    for atributo in ("entorno", "lugar"):
        agregar(atributo, None, datos[atributo])

    for subcategoria in ("periodo_dia", "estacion", "meteorologia"):
        agregar("momento", subcategoria, datos["momento"][subcategoria])

    personas = datos["personas"]
    agregar("personas", "cantidad", personas["cantidad"])

    for subcategoria in ("grupos_edad", "sexo_aparente"):
        valores = personas[subcategoria]
        if not isinstance(valores, list):
            raise ValueError(f"personas/{subcategoria} debe ser una lista.")

        for valor in valores:
            agregar("personas", subcategoria, valor)

    for animal in datos["animales"]:
        agregar("animales", animal["tipo"], animal["cantidad"])

    return filas


def aplicar_documentacion(
    libro,
    nombre: str,
    datos: dict,
):
    """Apply one agent result to an already-open workbook without saving it.

    Workbook persistence is owned by the caller so a batch can be committed
    with a single save operation.
    """
    filas_parametros = preparar_parametros(
        nombre,
        datos,
    )

    hoja_imagenes = libro["imagenes"]
    hoja_parametros = libro["parametros"]

    columnas = {
        celda.value: celda.column
        for celda in hoja_imagenes[4]
        if celda.value
    }

    columna_nombre = columnas["nombre_imagen"]
    columna_descripcion = columnas["descripcion"]

    coincidencias = [
        fila
        for fila in range(5, hoja_imagenes.max_row + 1)
        if hoja_imagenes.cell(
            fila,
            columna_nombre,
        ).value == nombre
    ]

    if len(coincidencias) != 1:
        raise ValueError(
            "La imagen debe aparecer exactamente una vez "
            "en la hoja imagenes."
        )

    cabeceras = [
        hoja_parametros.cell(4, columna).value
        for columna in range(2, 6)
    ]

    if cabeceras != [
        "nombre_imagen",
        "atributo",
        "subcategoria",
        "valor",
    ]:
        raise ValueError(
            "Revisa B4:E4 en parametros: nombre_imagen, "
            "atributo, subcategoria, valor."
        )

    hoja_imagenes.cell(
        coincidencias[0],
        columna_descripcion,
    ).value = datos["descripcion"]

    for fila in range(
        5,
        hoja_parametros.max_row + 1,
    ):
        if hoja_parametros.cell(fila, 2).value == nombre:
            for columna in range(2, 6):
                hoja_parametros.cell(
                    fila,
                    columna,
                ).value = None

    disponibles = [
        fila
        for fila in range(
            5,
            hoja_parametros.max_row + 1,
        )
        if all(
            hoja_parametros.cell(
                fila,
                columna,
            ).value is None
            for columna in range(2, 6)
        )
    ]

    siguiente = max(
        5,
        hoja_parametros.max_row + 1,
    )

    for posicion, valores in enumerate(
        filas_parametros
    ):
        if posicion < len(disponibles):
            fila_destino = disponibles[posicion]
        else:
            fila_destino = siguiente
            siguiente += 1

        for columna, valor in enumerate(
            valores,
            start=2,
        ):
            celda = hoja_parametros.cell(
                fila_destino,
                columna,
            )
            celda.value = valor

            if isinstance(valor, str):
                celda.data_type = "s"

    hoja_imagenes.cell(
        coincidencias[0],
        columna_descripcion,
    ).data_type = "s"


# ============================================================
# PESTAÑA: DESCRIBIR IMÁGENES
# ============================================================

if seccion == "Describir Imágenes":
    st.subheader("Descripción de las imágenes con IA generativa")

    if "aviso_documentador" in st.session_state:
        st.success(st.session_state.pop("aviso_documentador"))

    if "resultado_lote_documentacion" in st.session_state:
        resultado = st.session_state.pop("resultado_lote_documentacion")

        st.success(
            f"Documentadas correctamente: {len(resultado['correctas'])}"
        )

        if resultado["correctas"]:
            st.caption(", ".join(resultado["correctas"]))

        if resultado["errores"]:
            st.warning(
                f"Con error: {len(resultado['errores'])}"
            )

            for item in resultado["errores"]:
                st.write(f"- {item['imagen']}: {item['error']}")

    sin_descripcion = (
        tabla_excel["descripcion"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
    )

    nombres_documentables = sorted(
        tabla_excel.loc[sin_descripcion, "nombre_imagen"]
        .dropna()
        .astype(str)
        .unique()
    )

    documentables_con_miniatura = []

    for nombre in nombres_documentables:
        ruta_mini = REDUCIDAS / f"mini-{Path(nombre).stem}.jpg"

        if ruta_mini.is_file():
            documentables_con_miniatura.append(nombre)

    if not documentables_con_miniatura:
        if nombres_documentables:
            st.info(
                "Hay imágenes sin descripción, pero ninguna tiene miniatura "
                "disponible en la carpeta pendientes."
            )
        else:
            st.info("No hay imágenes pendientes de describir.")
    else:
        st.write(
            "Selecciona las miniaturas pendientes que quieras documentar"
        )

        st.caption(
            "Sólo se muestran imágenes con miniatura creada y "
            "sin descripción en Excel."
        )

        if st.button(
            "Seleccionar todas",
            key="seleccionar_todas_documentacion",
        ):
            for nombre in documentables_con_miniatura:
                st.session_state[f"documentar_{nombre}"] = True

        with st.container(height=280, horizontal=True):
            for nombre in documentables_con_miniatura:
                ruta_mini = REDUCIDAS / f"mini-{Path(nombre).stem}.jpg"

                with st.container(width=180):
                    vista = preparar_vista_previa(ruta_mini, 160)

                    st.image(
                        vista,
                        width=150,
                        caption=nombre,
                    )

                    st.checkbox(
                        "Seleccionar",
                        key=f"documentar_{nombre}",
                    )

        seleccion_documentar = [
            nombre
            for nombre in documentables_con_miniatura
            if st.session_state.get(f"documentar_{nombre}", False)
        ]

        st.write(f"Seleccionadas: {len(seleccion_documentar)}")

        if seleccion_documentar:
            st.caption(", ".join(seleccion_documentar))

        st.caption(
            "Cada miniatura se subirá temporalmente a Blob Storage, "
            "se generará una SAS y se borrará al terminar correctamente."
        )

        if st.button(
            "Documentar seleccionadas",
            disabled=not seleccion_documentar,
            type="primary",
            key="documentar_lote",
        ):
            progreso = st.progress(0)
            estado = st.empty()

            errores = []
            preparados = []

            credencial = DefaultAzureCredential()

            servicio_blob = BlobServiceClient(
                account_url=URL_CUENTA_BLOB,
                credential=credencial,
            )

            ahora = datetime.now(timezone.utc)

            clave_delegacion = servicio_blob.get_user_delegation_key(
                key_start_time=ahora - timedelta(minutes=5),
                key_expiry_time=ahora + timedelta(hours=1),
            )

            libro = None

            try:
                libro = load_workbook(EXCEL)

                with AIProjectClient(
                    endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"],
                    credential=credencial,
                ) as proyecto:
                    with proyecto.get_openai_client() as cliente:
                        for posicion, nombre_documentar in enumerate(
                            seleccion_documentar,
                            start=1,
                        ):
                            ruta_vista = (
                                REDUCIDAS
                                / f"mini-{Path(nombre_documentar).stem}.jpg"
                            )

                            nombre_blob = None

                            estado.write(
                                f"Procesando {posicion}/"
                                f"{len(seleccion_documentar)}: "
                                f"{nombre_documentar}"
                            )

                            try:
                                nombre_blob, url_documentar = (
                                    subir_y_generar_sas(
                                        ruta_vista,
                                        servicio_blob,
                                        clave_delegacion,
                                    )
                                )

                                datos_documentador = documentar_imagen(
                                    url_documentar,
                                    cliente,
                                )

                                aplicar_documentacion(
                                    libro,
                                    nombre_documentar,
                                    datos_documentador,
                                )

                            except (ValueError, KeyError, TypeError) as error:
                                errores.append(
                                    {
                                        "imagen": nombre_documentar,
                                        "error": str(error),
                                    }
                                )

                            except Exception as error:
                                errores.append(
                                    {
                                        "imagen": nombre_documentar,
                                        "error": (
                                            "La operación ha fallado. "
                                            "El blob temporal se conserva "
                                            "para poder diagnosticar. "
                                            f"Detalle: {error}"
                                        ),
                                    }
                                )

                            else:
                                preparados.append(
                                    {
                                        "imagen": nombre_documentar,
                                        "blob": nombre_blob,
                                    }
                                )

                            progreso.progress(
                                posicion / len(seleccion_documentar)
                            )

                if preparados:
                    libro.save(EXCEL)

            except PermissionError:
                for item in preparados:
                    errores.append(
                        {
                            "imagen": item["imagen"],
                            "error": (
                                "No se puede guardar el Excel. "
                                "Comprueba que está cerrado y tienes "
                                "permiso de escritura."
                            ),
                        }
                    )

                preparados = []

            finally:
                if libro is not None:
                    libro.close()

            correctas = []

            for item in preparados:
                try:
                    borrar_blob(
                        item["blob"],
                        servicio_blob,
                    )

                except Exception as error:
                    errores.append(
                        {
                            "imagen": item["imagen"],
                            "error": (
                                "La documentación se ha guardado, "
                                "pero no se pudo borrar el blob temporal: "
                                f"{error}"
                            ),
                        }
                    )

                else:
                    correctas.append(
                        item["imagen"]
                    )

            st.session_state["resultado_lote_documentacion"] = {
                "correctas": correctas,
                "errores": errores,
            }

            st.rerun()


# ============================================================
# PESTAÑA: AÑADIR PERSONAS
# ============================================================

if seccion == "Añadir Personas":
    st.subheader("Identificación manual de personas")


    # ---------------------------------------------------------
    # EXCEL
    # ---------------------------------------------------------

    @st.cache_data(show_spinner=False)
    def leer_parametros() -> pd.DataFrame:

        tabla = pd.read_excel(
            EXCEL,
            sheet_name="parametros",
            header=3,
            usecols="B:E",
        )

        return tabla.dropna(axis=0, how="all")

    if st.button(
        "Refrescar datos",
        key="refrescar_personas",
    ):
        leer_parametros.clear()
        st.rerun()

        
    def valor_es_true(valor) -> bool:

        return str(valor).strip().lower() in {
            "true",
            "1",
            "sí",
            "si",
        }


    def guardar_lote(
        revisadas: set[str],
        borradores: dict[str, list[str]],
    ):
        """
        Guarda todas las fotografías revisadas en una única
        apertura y escritura del Excel.
        """

        libro = load_workbook(EXCEL)

        try:
            hoja = libro["parametros"]

            # -------------------------------------------------
            # BORRAR IDENTIFICACIONES ANTERIORES
            # sólo de las fotografías que vamos a guardar
            # -------------------------------------------------

            for fila in range(5, hoja.max_row + 1):

                nombre = hoja.cell(fila, 2).value
                atributo = hoja.cell(fila, 3).value
                subcategoria = hoja.cell(fila, 4).value

                if (
                    nombre in revisadas
                    and atributo == "personas"
                    and subcategoria in (
                        "identificacion",
                        "identificacion_completa",
                    )
                ):
                    for columna in range(2, 6):
                        hoja.cell(fila, columna).value = None

            # -------------------------------------------------
            # PREPARAR NUEVAS FILAS
            # -------------------------------------------------

            nuevas_filas = []

            for nombre_imagen in sorted(revisadas):

                personas = borradores.get(
                    nombre_imagen,
                    [],
                )

                for persona in personas:
                    nuevas_filas.append(
                        (
                            nombre_imagen,
                            "personas",
                            "identificacion",
                            persona,
                        )
                    )

                nuevas_filas.append(
                    (
                        nombre_imagen,
                        "personas",
                        "identificacion_completa",
                        True,
                    )
                )

            # -------------------------------------------------
            # BUSCAR HUECOS DISPONIBLES
            # -------------------------------------------------

            disponibles = [
                fila
                for fila in range(5, hoja.max_row + 1)
                if all(
                    hoja.cell(fila, columna).value is None
                    for columna in range(2, 6)
                )
            ]

            siguiente = max(
                5,
                hoja.max_row + 1,
            )

            # -------------------------------------------------
            # ESCRIBIR
            # -------------------------------------------------

            for posicion, valores in enumerate(nuevas_filas):

                if posicion < len(disponibles):
                    fila_destino = disponibles[posicion]
                else:
                    fila_destino = siguiente
                    siguiente += 1

                for columna, valor in enumerate(
                    valores,
                    start=2,
                ):
                    hoja.cell(
                        fila_destino,
                        columna,
                    ).value = valor

            libro.save(EXCEL)

        finally:
            libro.close()


    # ---------------------------------------------------------
    # LEER DATOS
    # ---------------------------------------------------------

    parametros = leer_parametros()


    # ---------------------------------------------------------
    # FOTOGRAFÍAS CON PERSONAS
    # ---------------------------------------------------------

    filas_cantidad = parametros[
        (parametros["atributo"] == "personas")
        & (parametros["subcategoria"] == "cantidad")
    ].copy()

    filas_cantidad["valor_num"] = pd.to_numeric(
        filas_cantidad["valor"],
        errors="coerce",
    )

    imagenes_con_personas = set(
        filas_cantidad.loc[
            filas_cantidad["valor_num"] > 0,
            "nombre_imagen",
        ]
        .dropna()
        .astype(str)
    )


    # ---------------------------------------------------------
    # FOTOGRAFÍAS YA REVISADAS EN EXCEL
    # ---------------------------------------------------------

    filas_revisadas = parametros[
        (parametros["atributo"] == "personas")
        & (
            parametros["subcategoria"]
            == "identificacion_completa"
        )
    ]

    imagenes_revisadas_excel = set(
        filas_revisadas.loc[
            filas_revisadas["valor"].apply(valor_es_true),
            "nombre_imagen",
        ]
        .dropna()
        .astype(str)
    )

    pendientes_excel = (
        imagenes_con_personas
        - imagenes_revisadas_excel
    )


    # ---------------------------------------------------------
    # PERSONAS YA CONOCIDAS EN EXCEL
    # ---------------------------------------------------------

    personas_conocidas_excel = set(
        parametros.loc[
            (parametros["atributo"] == "personas")
            & (
                parametros["subcategoria"]
                == "identificacion"
            ),
            "valor",
        ]
        .dropna()
        .astype(str)
        .str.strip()
    )


    # ---------------------------------------------------------
    # ESTADO DE LA SESIÓN
    # ---------------------------------------------------------

    if "borradores_identificacion" not in st.session_state:
        st.session_state["borradores_identificacion"] = {}

    if "revisadas_sesion" not in st.session_state:
        st.session_state["revisadas_sesion"] = set()

    borradores = st.session_state["borradores_identificacion"]
    revisadas_sesion = st.session_state["revisadas_sesion"]


    # ---------------------------------------------------------
    # GUARDADO GENERAL
    # ---------------------------------------------------------

    st.write(
        f"Fotografías pendientes en Excel: "
        f"{len(pendientes_excel)}"
    )

    if revisadas_sesion:
        st.info(
            f"Fotografías revisadas pendientes de guardar: "
            f"{len(revisadas_sesion)}"
        )

        if st.button(
            "Guardar cambios en Excel",
            type="primary",
        ):

            with st.spinner("Guardando cambios en Excel..."):
                guardar_lote(
                    revisadas_sesion,
                    borradores,
                )

            leer_parametros.clear()

            for nombre in list(revisadas_sesion):
                borradores.pop(nombre, None)

            st.session_state["revisadas_sesion"] = set()
            st.session_state.pop("imagen_identificar", None)

            st.success("Identificaciones guardadas en Excel.")
            st.rerun()


    # ---------------------------------------------------------
    # FILTRO DE VISUALIZACIÓN
    # ---------------------------------------------------------

    solo_pendientes = st.checkbox(
        "Mostrar sólo fotografías pendientes",
        value=True,
    )

    if solo_pendientes:
        imagenes_mostradas = sorted(
            pendientes_excel - revisadas_sesion
        )
    else:
        imagenes_mostradas = sorted(
            imagenes_con_personas
        )

    hay_imagenes_mostradas = bool(imagenes_mostradas)

    if not hay_imagenes_mostradas:
        if solo_pendientes and revisadas_sesion:
            st.info(
                "Todas las fotografías pendientes están revisadas "
                "en memoria. Guarda los cambios en Excel."
            )
        elif solo_pendientes:
            st.success("No hay fotografías pendientes de revisar.")
        else:
            st.info("No hay fotografías con personas.")


    # ---------------------------------------------------------
    # CINTA DE IMÁGENES
    # ---------------------------------------------------------

    if hay_imagenes_mostradas:
        st.write(
            f"Fotografías mostradas: {len(imagenes_mostradas)}"
        )

        if (
            "imagen_identificar" not in st.session_state
            or st.session_state["imagen_identificar"] not in imagenes_mostradas
        ):
            st.session_state["imagen_identificar"] = imagenes_mostradas[0]

        with st.container(
            height=240,
            horizontal=True,
        ):

            for nombre in imagenes_mostradas:
                ruta = ORIGINALES / nombre

                if ruta.is_file():
                    with st.container(width=170):
                        vista = preparar_vista_previa(ruta, 160)

                        st.image(
                            vista,
                            width=150,
                        )

                        if st.button(
                            nombre,
                            key=f"abrir_{nombre}",
                            use_container_width=True,
                        ):
                            st.session_state["imagen_identificar"] = nombre
                            st.rerun()

        nombre_actual = st.session_state["imagen_identificar"]


        # ---------------------------------------------------------
        # CREAR BORRADOR DE LA FOTO SI TODAVÍA NO EXISTE
        # ---------------------------------------------------------

        if nombre_actual not in borradores:
            identificaciones_guardadas = (
                parametros.loc[
                    (
                        parametros["nombre_imagen"]
                        == nombre_actual
                    )
                    & (
                        parametros["atributo"]
                        == "personas"
                    )
                    & (
                        parametros["subcategoria"]
                        == "identificacion"
                    ),
                    "valor",
                ]
                .dropna()
                .astype(str)
                .tolist()
            )

            borradores[nombre_actual] = identificaciones_guardadas

        identificaciones_actuales = borradores[nombre_actual]


        # ---------------------------------------------------------
        # IMAGEN SELECCIONADA
        # ---------------------------------------------------------

        st.divider()

        ruta_actual = ORIGINALES / nombre_actual

        col_imagen, col_personas = st.columns([2, 1])

        with col_imagen:
            st.write(f"**{nombre_actual}**")

            if ruta_actual.is_file():
                vista_grande = preparar_vista_previa(
                    ruta_actual,
                    700,
                )

                st.image(
                    vista_grande,
                    width=600,
                )
            else:
                st.warning("No se encuentra la imagen original.")


        # ---------------------------------------------------------
        # IDENTIFICACIÓN
        # ---------------------------------------------------------

        with col_personas:
            st.write("### Personas")

            if identificaciones_actuales:
                st.write("**Identificadas:**")

                for persona in list(identificaciones_actuales):
                    col_nombre, col_quitar = st.columns([4, 1])

                    with col_nombre:
                        st.write(persona)

                    with col_quitar:
                        if st.button(
                            "✕",
                            key=f"quitar_{nombre_actual}_{persona}",
                            help=f"Quitar {persona}",
                        ):
                            identificaciones_actuales.remove(persona)
                            st.rerun()
            else:
                st.write("**Identificadas:** ninguna")

            personas_conocidas_sesion = set(
                personas_conocidas_excel
            )

            for lista in borradores.values():
                personas_conocidas_sesion.update(lista)

            disponibles = sorted(
                persona
                for persona in personas_conocidas_sesion
                if persona not in identificaciones_actuales
            )

            with st.form(
                f"form_existente_{nombre_actual}",
                clear_on_submit=True,
            ):
                persona_existente = st.selectbox(
                    "Seleccionar persona conocida",
                    options=[""] + disponibles,
                )

                añadir_existente = st.form_submit_button(
                    "Añadir persona seleccionada",
                    use_container_width=True,
                )

            if añadir_existente and persona_existente:
                if persona_existente not in identificaciones_actuales:
                    identificaciones_actuales.append(persona_existente)

                st.rerun()

            st.divider()

            with st.form(
                f"form_nueva_{nombre_actual}",
                clear_on_submit=True,
            ):
                nueva_persona = st.text_input(
                    "Añadir otra persona"
                )

                añadir_nueva = st.form_submit_button(
                    "Añadir nueva persona",
                    use_container_width=True,
                )

            if añadir_nueva:
                nueva = nueva_persona.strip()

                if nueva and nueva not in identificaciones_actuales:
                    identificaciones_actuales.append(nueva)

                st.rerun()

            st.divider()

            if st.button(
                "Dar fotografía por revisada",
                type="primary",
                use_container_width=True,
            ):
                revisadas_sesion.add(nombre_actual)

                restantes = [
                    nombre
                    for nombre in imagenes_mostradas
                    if nombre != nombre_actual
                ]

                if restantes:
                    st.session_state["imagen_identificar"] = restantes[0]
                else:
                    st.session_state.pop("imagen_identificar", None)

                st.rerun()


# ============================================================
# PESTAÑA: MODIFICAR PROCESADAS
# ============================================================

def guardar_descripcion_modificada(
    nombre_imagen: str,
    descripcion_nueva: str,
):
    """Actualiza sólo la descripción y registra el cambio en el historial."""
    libro = load_workbook(EXCEL)

    try:
        hoja_imagenes = libro["imagenes"]

        columnas_imagenes = {
            celda.value: celda.column
            for celda in hoja_imagenes[4]
            if celda.value
        }

        if (
            "nombre_imagen" not in columnas_imagenes
            or "descripcion" not in columnas_imagenes
        ):
            raise ValueError(
                "La hoja imagenes debe contener nombre_imagen y descripcion."
            )

        columna_nombre = columnas_imagenes["nombre_imagen"]
        columna_descripcion = columnas_imagenes["descripcion"]

        coincidencias = [
            fila
            for fila in range(5, hoja_imagenes.max_row + 1)
            if hoja_imagenes.cell(
                fila,
                columna_nombre,
            ).value == nombre_imagen
        ]

        if len(coincidencias) != 1:
            raise ValueError(
                "La imagen debe aparecer exactamente una vez "
                "en la hoja imagenes."
            )

        fila_imagen = coincidencias[0]
        descripcion_anterior = hoja_imagenes.cell(
            fila_imagen,
            columna_descripcion,
        ).value

        if descripcion_anterior == descripcion_nueva:
            return False

        if "historial_descripciones" not in libro.sheetnames:
            raise ValueError(
                "No existe la hoja historial_descripciones."
            )

        hoja_historial = libro["historial_descripciones"]

        cabeceras_historial = [
            hoja_historial.cell(4, columna).value
            for columna in range(2, 6)
        ]

        cabeceras_esperadas = [
            "nombre_imagen",
            "fecha_modificacion",
            "descripcion_anterior",
            "descripcion_nueva",
        ]

        if cabeceras_historial != cabeceras_esperadas:
            raise ValueError(
                "Revisa B4:E4 en historial_descripciones: "
                "nombre_imagen, fecha_modificacion, "
                "descripcion_anterior, descripcion_nueva."
            )

        fila_historial = None

        for fila in range(5, hoja_historial.max_row + 1):
            if all(
                hoja_historial.cell(fila, columna).value is None
                for columna in range(2, 6)
            ):
                fila_historial = fila
                break

        if fila_historial is None:
            fila_historial = max(
                5,
                hoja_historial.max_row + 1,
            )

        fecha_modificacion = datetime.now(
            ZoneInfo("Europe/Madrid")
        ).replace(tzinfo=None)

        hoja_historial.cell(fila_historial, 2).value = nombre_imagen

        celda_fecha = hoja_historial.cell(fila_historial, 3)
        celda_fecha.value = fecha_modificacion
        celda_fecha.number_format = "dd/mm/yyyy hh:mm:ss"

        hoja_historial.cell(fila_historial, 4).value = descripcion_anterior
        hoja_historial.cell(fila_historial, 5).value = descripcion_nueva

        hoja_imagenes.cell(
            fila_imagen,
            columna_descripcion,
        ).value = descripcion_nueva

        hoja_imagenes.cell(
            fila_imagen,
            columna_descripcion,
        ).data_type = "s"

        libro.save(EXCEL)
        return True

    finally:
        libro.close()


if seccion == "Modificar procesadas":
    st.subheader("Modificación de la descripción de imágenes procesadas")

    if "aviso_modificar_descripcion" in st.session_state:
        st.success(
            st.session_state.pop("aviso_modificar_descripcion")
        )

    nombres_catalogo = (
        tabla_excel["nombre_imagen"]
        .dropna()
        .astype(str)
        .tolist()
    )

    nombres_procesados = [
        nombre
        for nombre in sorted(nombres_catalogo)
        if (
            REDUCIDAS_PROCESADAS
            / f"mini-{Path(nombre).stem}.jpg"
        ).is_file()
    ]

    total_procesadas = len(nombres_procesados)

    filtro_nombre = st.text_input(
        "Filtrar por nombre",
        value="",
        placeholder="Ej.: 20260104*",
        help=(
            "Puedes usar * como comodín. "
            "Si no lo usas, se buscará el texto en cualquier parte del nombre."
        ),
        key="filtro_modificar_procesadas",
    ).strip()

    if filtro_nombre:
        patron = filtro_nombre.lower()

        if "*" not in patron and "?" not in patron:
            patron = f"*{patron}*"

        nombres_procesados = [
            nombre
            for nombre in nombres_procesados
            if fnmatch(nombre.lower(), patron)
        ]

    if not nombres_procesados:
        st.warning(
            "No hay miniaturas procesadas que coincidan con el filtro."
        )

    else:
        if (
            "imagen_modificar_procesada" not in st.session_state
            or st.session_state["imagen_modificar_procesada"]
            not in nombres_procesados
        ):
            st.session_state["imagen_modificar_procesada"] = (
                nombres_procesados[0]
            )

        nombre_actual = st.selectbox(
            "Seleccionar fotografía",
            options=nombres_procesados,
            key="imagen_modificar_procesada",
        )

        st.write(
            f"Miniaturas mostradas: {len(nombres_procesados)} "
            f"de {total_procesadas}"
        )

        def seleccionar_procesada(nombre: str):
            st.session_state["imagen_modificar_procesada"] = nombre

        with st.container(
            height=230,
            horizontal=True,
        ):
            for nombre in nombres_procesados:
                ruta_mini = (
                    REDUCIDAS_PROCESADAS
                    / f"mini-{Path(nombre).stem}.jpg"
                )

                with st.container(width=170):
                    st.image(
                        ruta_mini,
                        width=150,
                        caption=nombre,
                    )

                    st.button(
                        "Seleccionar",
                        key=f"modificar_{nombre}",
                        use_container_width=True,
                        on_click=seleccionar_procesada,
                        args=(nombre,),
                    )

        coincidencia = tabla_excel.loc[
            tabla_excel["nombre_imagen"].astype(str)
            == nombre_actual
        ]

        if len(coincidencia) != 1:
            st.error(
                "La imagen seleccionada no aparece exactamente "
                "una vez en Excel."
            )

        else:
            descripcion_actual = coincidencia.iloc[0].get(
                "descripcion"
            )

            if pd.isna(descripcion_actual):
                descripcion_actual = ""
            else:
                descripcion_actual = str(descripcion_actual)

            ruta_mini_actual = (
                REDUCIDAS_PROCESADAS
                / f"mini-{Path(nombre_actual).stem}.jpg"
            )

            st.divider()

            col_imagen, col_descripcion = st.columns([1, 2])

            with col_imagen:
                st.write(f"**{nombre_actual}**")
                st.image(
                    ruta_mini_actual,
                    use_container_width=True,
                )

            with col_descripcion:
                descripcion_editada = st.text_area(
                    "Descripción",
                    value=descripcion_actual,
                    height=220,
                    key=f"descripcion_modificar_{nombre_actual}",
                )

                hay_cambios = (
                    descripcion_editada != descripcion_actual
                )

                if st.button(
                    "Guardar descripción",
                    type="primary",
                    disabled=not hay_cambios,
                    key=f"guardar_descripcion_{nombre_actual}",
                ):
                    try:
                        guardado = guardar_descripcion_modificada(
                            nombre_actual,
                            descripcion_editada,
                        )

                    except PermissionError:
                        st.error(
                            "No se puede guardar el Excel. "
                            "Comprueba que está cerrado."
                        )

                    except Exception as error:
                        st.error(
                            f"Error al guardar la descripción: {error}"
                        )

                    else:
                        if guardado:
                            st.session_state[
                                "aviso_modificar_descripcion"
                            ] = (
                                f"Descripción actualizada: {nombre_actual}"
                            )
                            st.rerun()


# ============================================================
# GENERACIÓN DE JSON RAG
# ============================================================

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


def leer_datos_rag() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lee las hojas necesarias para construir ``rag_fotos.json``."""
    imagenes = pd.read_excel(
        EXCEL,
        sheet_name="imagenes",
        header=3,
    )

    parametros = pd.read_excel(
        EXCEL,
        sheet_name="parametros",
        header=3,
        usecols="B:E",
    )

    imagenes = imagenes.dropna(axis=0, how="all")
    parametros = parametros.dropna(axis=0, how="all")

    imagenes = imagenes.loc[
        :,
        ~imagenes.columns.astype(str).str.startswith("Unnamed:")
    ]

    return imagenes, parametros


def normalizar_valor_json(valor):
    """Convierte valores de pandas/Excel a tipos serializables en JSON."""
    if valor is None:
        return None

    try:
        if pd.isna(valor):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(valor, pd.Timestamp):
        return valor.strftime("%d/%m/%Y")

    if hasattr(valor, "strftime") and not isinstance(valor, str):
        try:
            return valor.strftime("%d/%m/%Y")
        except (TypeError, ValueError):
            pass

    if hasattr(valor, "item"):
        try:
            return valor.item()
        except (AttributeError, ValueError):
            pass

    return valor


def obtener_componentes_fecha(valor_fecha):
    """Devuelve fecha legible, número de mes, nombre del mes y día."""
    if valor_fecha is None:
        return None, None, None, None

    try:
        if pd.isna(valor_fecha):
            return None, None, None, None
    except (TypeError, ValueError):
        pass

    fecha = pd.to_datetime(
        valor_fecha,
        errors="coerce",
    )

    if pd.isna(fecha):
        return None, None, None, None

    mes_numero = int(fecha.month)
    dia = int(fecha.day)

    return (
        fecha.strftime("%d/%m/%Y"),
        mes_numero,
        MESES[mes_numero],
        dia,
    )


def obtener_parametros_imagen(
    parametros: pd.DataFrame,
    nombre_imagen: str,
) -> list[dict]:
    """Devuelve todas las filas de parámetros asociadas a una imagen."""
    filas = parametros.loc[
        parametros["nombre_imagen"].astype(str) == nombre_imagen,
        ["atributo", "subcategoria", "valor"],
    ]

    resultado = []

    for _, fila in filas.iterrows():
        resultado.append(
            {
                "atributo": normalizar_valor_json(fila["atributo"]),
                "subcategoria": normalizar_valor_json(fila["subcategoria"]),
                "valor": normalizar_valor_json(fila["valor"]),
            }
        )

    return resultado


def generar_rag() -> list[dict]:
    """Genera ``datos/rag_fotos.json`` a partir del catálogo Excel."""
    imagenes, parametros = leer_datos_rag()
    registros = []

    for _, fila in imagenes.iterrows():
        nombre_imagen = fila.get("nombre_imagen")
        descripcion = fila.get("descripcion")

        if pd.isna(nombre_imagen) or pd.isna(descripcion):
            continue

        nombre_imagen = str(nombre_imagen).strip()
        descripcion = str(descripcion).strip()

        if not descripcion:
            continue

        datos_imagen = {}

        for campo, valor in fila.items():
            campo = str(campo)

            if campo == "hora":
                if pd.isna(valor):
                    datos_imagen[campo] = None
                elif hasattr(valor, "strftime"):
                    datos_imagen[campo] = valor.strftime("%H:%M:%S")
                else:
                    datos_imagen[campo] = str(valor)
            else:
                datos_imagen[campo] = normalizar_valor_json(valor)

        datos_imagen["nombre_imagen"] = nombre_imagen
        datos_imagen["descripcion"] = descripcion

        (
            fecha_legible,
            mes_numero,
            mes,
            dia,
        ) = obtener_componentes_fecha(fila.get("fecha"))

        datos_imagen["fecha"] = fecha_legible
        datos_imagen["mes_numero"] = mes_numero
        datos_imagen["mes"] = mes
        datos_imagen["dia"] = dia

        parametros_foto = obtener_parametros_imagen(
            parametros,
            nombre_imagen,
        )

        registros.append(
            {
                "nombre_imagen": nombre_imagen,
                "datos_imagen": datos_imagen,
                "parametros": parametros_foto,
            }
        )

    SALIDA_RAG.parent.mkdir(parents=True, exist_ok=True)

    with SALIDA_RAG.open("w", encoding="utf-8") as archivo:
        json.dump(
            registros,
            archivo,
            ensure_ascii=False,
            indent=2,
        )

    return registros


# ============================================================
# PESTAÑA: GENERAR JSON RAG
# ============================================================

if seccion == "Generar JSON RAG":
    st.subheader("Generación de JSON RAG")

    st.write(
        "Genera el fichero `rag_fotos.json` a partir del catálogo "
        "`PyPhotosAI.xlsx`."
    )
    st.write(f"Excel: `{EXCEL}`")
    st.write(f"Salida: `{SALIDA_RAG}`")

    if st.button(
        "Generar JSON RAG",
        type="primary",
        key="generar_json_rag",
    ):
        try:
            registros = generar_rag()
            st.success(
                "JSON generado correctamente. "
                f"Fotografías incluidas: {len(registros)}"
            )
        except Exception as error:
            st.error(f"Error al generar el JSON: {error}")

    if st.button(
        "Actualizar Azure AI Search",
        type="primary",
        key="actualizar_azure_search",
    ):
        try:
            recrear_indice()
            completar_indice()
            st.success("Índice reconstruido y completado correctamente.")
        except Exception as error:
            st.error(f"Error al reconstruir el índice: {error}")