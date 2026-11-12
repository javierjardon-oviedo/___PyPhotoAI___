"""
PyPhotoAI - Aplicación RAG

Aplicación Streamlit independiente para preparar y consultar el RAG de PyPhotoAI.

Funciones principales:
- Generar ``datos/rag_fotos.json`` a partir de ``datos/PyPhotosAI.xlsx``.
- Mantener una conversación con el agente ``pyphotoai-buscador`` en Microsoft Foundry.
- Mostrar progresivamente la respuesta del agente mediante streaming.
- Detectar los nombres de imágenes devueltos por el agente.
- Recuperar y mostrar las miniaturas correspondientes.
- Reiniciar la conversación sin afectar al catálogo ni al fichero RAG.

La aplicación utiliza Excel como fuente estructurada del catálogo y Foundry como
backend de consulta. El historial visible se conserva en ``st.session_state`` y
la conversación remota se identifica mediante ``rag_conversation_id``.
"""

from pathlib import Path
import json

from PIL import Image

import pandas as pd
import streamlit as st

import os
import re

import time

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient


# ============================================================
# CONFIGURACIÓN
# ============================================================

RAIZ = Path(__file__).resolve().parent.parent

EXCEL = RAIZ / "datos" / "PyPhotosAI.xlsx"
SALIDA = RAIZ / "datos" / "rag_fotos.json"
REDUCIDAS = RAIZ / "imagenes" / "reducidas" / "procesadas"

load_dotenv(RAIZ / ".env")

AZURE_AI_PROJECT_ENDPOINT = os.environ["AZURE_AI_PROJECT_ENDPOINT"]
AZURE_AI_AGENT_NAME = os.environ["AZURE_AI_RAG_AGENT_NAME"]


st.set_page_config(
    page_title="PyPhotoAI - RAG",
    layout="wide",
)


# ============================================================
# LECTURA DE DATOS
# ============================================================

def leer_datos():
    """
    Lee las hojas necesarias del catálogo PyPhotoAI.

    Carga la hoja ``imagenes`` y la hoja ``parametros`` del Excel, elimina
    filas completamente vacías y descarta columnas auxiliares ``Unnamed``.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            DataFrames de imágenes y parámetros.
    """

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

    imagenes = imagenes.dropna(
        axis=0,
        how="all",
    )

    parametros = parametros.dropna(
        axis=0,
        how="all",
    )

    imagenes = imagenes.loc[
        :,
        ~imagenes.columns.astype(str).str.startswith("Unnamed:")
    ]

    return imagenes, parametros


def valores_parametro(
    parametros: pd.DataFrame,
    nombre_imagen: str,
    atributo: str,
    subcategoria=None,
):
    """
    Recupera todos los valores de un atributo para una fotografía.

    Si ``subcategoria`` es ``None``, sólo toma filas sin subcategoría.
    Si se especifica, filtra también por ese valor.

    Returns:
        list[str]: valores encontrados, limpios y convertidos a texto.
    """

    filtro = (
        (parametros["nombre_imagen"] == nombre_imagen)
        & (parametros["atributo"] == atributo)
    )

    if subcategoria is None:
        filtro &= parametros["subcategoria"].isna()

    else:
        filtro &= (
            parametros["subcategoria"] == subcategoria
        )

    return (
        parametros.loc[filtro, "valor"]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )


def primer_valor(
    parametros: pd.DataFrame,
    nombre_imagen: str,
    atributo: str,
    subcategoria=None,
):
    """
    Devuelve el primer valor disponible de un atributo.

    Reutiliza ``valores_parametro`` y devuelve ``None`` si no existe ningún
    valor para la combinación solicitada.
    """

    valores = valores_parametro(
        parametros,
        nombre_imagen,
        atributo,
        subcategoria,
    )

    return valores[0] if valores else None


# ============================================================
# CONSTRUCCIÓN DEL JSON RAG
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


def normalizar_valor_json(valor):
    """
    Convierte valores procedentes de pandas/Excel a tipos serializables en JSON.

    Las fechas se formatean como ``dd/mm/aaaa`` para que sean legibles
    directamente por el usuario.
    """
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
    """
    Devuelve fecha legible y componentes de calendario.

    Returns:
        tuple[str | None, int | None, int | None, str | None, int | None]:
            fecha, año, número de mes, nombre del mes y día.
    """
    if valor_fecha is None:
        return None, None, None, None, None

    try:
        if pd.isna(valor_fecha):
            return None, None, None, None, None
    except (TypeError, ValueError):
        pass

    fecha = pd.to_datetime(
        valor_fecha,
        errors="coerce",
    )

    if pd.isna(fecha):
        return None, None, None, None, None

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
    """
    Devuelve todas las filas de la hoja parametros asociadas a una imagen.

    No se descarta ningún atributo, subcategoría ni valor.
    """
    filas = parametros.loc[
        parametros["nombre_imagen"].astype(str) == nombre_imagen,
        ["atributo", "subcategoria", "valor"],
    ]

    resultado = []

    for _, fila in filas.iterrows():
        resultado.append(
            {
                "atributo": normalizar_valor_json(
                    fila["atributo"]
                ),
                "subcategoria": normalizar_valor_json(
                    fila["subcategoria"]
                ),
                "valor": normalizar_valor_json(
                    fila["valor"]
                ),
            }
        )

    return resultado


# ============================================================
# GENERACIÓN DEL JSON RAG
# ============================================================

def generar_rag():
    """
    Genera ``datos/rag_fotos.json`` con todos los datos disponibles.

    Para cada fotografía se incluyen:
    - todos los campos de la hoja ``imagenes``;
    - fecha en formato ``dd/mm/aaaa``;
    - año, mes_numero, mes y día como campos separados;
    - todas las filas asociadas de la hoja ``parametros``.

    Se mantiene el criterio actual de incluir sólo fotografías documentadas,
    es decir, con ``nombre_imagen`` y ``descripcion`` válidos.

    Returns:
        list[dict]: registros escritos en el JSON.
    """
    imagenes, parametros = leer_datos()

    registros = []

    for _, fila in imagenes.iterrows():

        nombre_imagen = fila.get(
            "nombre_imagen"
        )

        descripcion = fila.get(
            "descripcion"
        )

        if pd.isna(nombre_imagen):
            continue

        if pd.isna(descripcion):
            continue

        nombre_imagen = str(
            nombre_imagen
        ).strip()

        descripcion = str(
            descripcion
        ).strip()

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
        ) = obtener_componentes_fecha(
            fila.get("fecha")
        )

        datos_imagen["fecha"] = fecha_legible
        datos_imagen["mes_numero"] = mes_numero
        datos_imagen["mes"] = mes
        datos_imagen["dia"] = dia


        parametros_foto = obtener_parametros_imagen(
            parametros,
            nombre_imagen,
        )

        registro = {
            "nombre_imagen": nombre_imagen,
            "datos_imagen": datos_imagen,
            "parametros": parametros_foto,
        }

        registros.append(
            registro
        )

    with SALIDA.open(
        "w",
        encoding="utf-8",
    ) as archivo:

        json.dump(
            registros,
            archivo,
            ensure_ascii=False,
            indent=2,
        )

    return registros


# ============================================================
# CHAT RAG
# ============================================================

@st.cache_resource
def obtener_cliente_proyecto():
    """
    Crea y reutiliza el cliente del proyecto Microsoft Foundry.

    ``st.cache_resource`` evita reconstruir el cliente y la credencial en cada
    rerun de Streamlit.
    """
    credencial = DefaultAzureCredential()

    return AIProjectClient(
        endpoint=AZURE_AI_PROJECT_ENDPOINT,
        credential=credencial,
    )


def inicializar_chat_rag():
    """
    Inicializa el estado local y remoto de la conversación RAG.

    ``rag_mensajes`` conserva el historial visible en Streamlit y
    ``rag_conversation_id`` identifica la conversación mantenida en Foundry.
    """
    if "rag_mensajes" not in st.session_state:
        st.session_state.rag_mensajes = []

    if "rag_conversation_id" not in st.session_state:
        cliente = obtener_cliente_proyecto()

        openai = cliente.get_openai_client(
            agent_name=AZURE_AI_AGENT_NAME
        )

        conversacion = openai.conversations.create()

        st.session_state.rag_conversation_id = conversacion.id


def llamar_agente_rag(pregunta: str, contenedor) -> str:
    """
    Envía una pregunta al agente RAG y muestra la respuesta en streaming.

    El texto se actualiza conforme llegan eventos ``response.output_text.delta``.
    Al finalizar se eliminan las referencias técnicas ``【n:n†source】`` que
    Foundry añade a la respuesta y que no son útiles en la interfaz.

    También mide el tiempo total de respuesta y lo imprime en consola.

    Returns:
        str: respuesta final limpia.
    """
    cliente = obtener_cliente_proyecto()

    openai = cliente.get_openai_client(
        agent_name=AZURE_AI_AGENT_NAME
    )

    inicio = time.perf_counter()

    stream = openai.responses.create(
        conversation=st.session_state.rag_conversation_id,
        input=pregunta,
        stream=True,
    )

    texto_completo = ""

    for evento in stream:
        if evento.type == "response.output_text.delta":
            texto_completo += evento.delta

            contenedor.markdown(
                texto_completo + "▌"
            )

    segundos = time.perf_counter() - inicio

    print(
        f"Tiempo agente RAG: {segundos:.2f} s"
    )

    texto_visible = limpiar_respuesta_rag(
        texto_completo
    )

    contenedor.markdown(
        texto_visible
    )

    return texto_visible


def extraer_nombres_imagen(texto: str) -> list[str]:
    """
    Extrae nombres válidos de imágenes de la respuesta del agente.

    Reconoce la convención de PyPhotoAI, por ejemplo
    ``20260105_153837.jpg``, ``20260126_184533(0).jpg`` o
    ``20260126_205854~2.jpg``, evitando falsos positivos como ``2.jpg``.

    Returns:
        list[str]: nombres únicos en el orden en que aparecen.
    """
    patron = r'(\d{8}_\d{6}(?:\(\d+\)|~\d+)?\.(?:jpg|jpeg|png|webp))'

    encontrados = re.findall(
        patron,
        texto,
        flags=re.IGNORECASE,
    )

    unicos = []
    vistos = set()

    for nombre in encontrados:
        clave = nombre.lower()

        if clave not in vistos:
            vistos.add(clave)
            unicos.append(nombre)

    return unicos

def mostrar_miniaturas(nombres_imagen):
    """
    Muestra las miniaturas recuperadas en una banda de seis columnas.

    Cada imagen se busca en ``REDUCIDAS`` usando el prefijo ``mini-``.
    Si no existe una miniatura, se muestra un aviso en su lugar.
    """
    if not nombres_imagen:
        return

    columnas = st.columns(6)

    for i, nombre in enumerate(nombres_imagen):
        nombre = str(nombre).strip()

        ruta_mini = REDUCIDAS / f"mini-{nombre}"

        with columnas[i % 6]:
            if ruta_mini.exists():
                st.image(
                    str(ruta_mini),
                    caption=nombre,
                    use_container_width=True,
                )
            else:
                st.warning(
                    f"No se encontró {nombre}"
                )

def reiniciar_chat_rag():
    """
    Inicia una nueva conversación RAG.

    Crea una conversación nueva en Foundry y vacía el historial visual de
    Streamlit. La conversación anterior deja de ser la activa de esta sesión.
    """
    cliente = obtener_cliente_proyecto()

    openai = cliente.get_openai_client(
        agent_name=AZURE_AI_AGENT_NAME
    )

    conversacion = openai.conversations.create()

    st.session_state.rag_conversation_id = conversacion.id
    st.session_state.rag_mensajes = []

def limpiar_respuesta_rag(texto: str) -> str:
    """
    Elimina las referencias técnicas de fuentes incluidas por Foundry.

    Ejemplo eliminado: ``【4:0†source】``.
    """
    return re.sub(
        r"【\d+:\d+†source】",
        "",
        texto,
    ).strip()


# ============================================================
# INTERFAZ
# ============================================================
# Dos áreas funcionales:
# - Consultar: conversación con el agente y visualización de miniaturas.
# - Generar JSON RAG: reconstrucción del fichero de conocimiento desde Excel.

st.title("PyPhotoAI - RAG")


tab_consultar, tab_generar = st.tabs(
    [
        "Consultar",
        "Generar JSON RAG",
    ]
)


# ============================================================
# PESTAÑA CONSULTAR
# ============================================================

with tab_consultar:
    st.subheader("Consultar fotografías")

    inicializar_chat_rag()

    col1, col2 = st.columns([5, 1])
    with col1:
        st.caption("Consulta al agente RAG de PyPhotoAI")
    with col2:
        if st.button(
            "Nueva conversación",
            key="nueva_conversacion_rag"
        ):
            reiniciar_chat_rag()
            st.rerun()

    for i, mensaje in enumerate(st.session_state.rag_mensajes):
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])

            imagenes = mensaje.get("imagenes", [])
            if mensaje["role"] == "assistant" and imagenes:
                if st.button(
                    f"Mostrar imágenes ({len(imagenes)})",
                    key=f"mostrar_imgs_{i}",
                ):
                    mostrar_miniaturas(imagenes)


    pregunta = st.chat_input("Pregunta algo sobre tus fotografías...")

    if pregunta:
        st.session_state.rag_mensajes.append(
            {
                "role": "user",
                "content": pregunta,
            }
        )

        with st.chat_message("user"):
            st.markdown(pregunta)

        with st.chat_message("assistant"):
            with st.spinner("Consultando al agente..."):
                try:
                    contenedor_respuesta = st.empty()

                    respuesta = llamar_agente_rag(
                        pregunta,
                        contenedor_respuesta,
                    )

                    imagenes = extraer_nombres_imagen(respuesta)

                    st.markdown(respuesta)

                    st.session_state.rag_mensajes.append(
                        {
                            "role": "assistant",
                            "content": respuesta,
                            "imagenes": imagenes,
                        }
                    )

                    st.rerun()


                except Exception as e:
                    error = f"Error al consultar el agente: {e}"
                    st.error(error)

                    st.session_state.rag_mensajes.append(
                        {
                            "role": "assistant",
                            "content": error,
                            "imagenes": [],
                        }
                    )



# ============================================================
# PESTAÑA GENERAR JSON RAG
# ============================================================

with tab_generar:

    st.subheader(
        "Generar JSON RAG"
    )

    st.write(
        "Genera el fichero `rag_fotos.json` "
        "a partir del catálogo `PyPhotosAI.xlsx`."
    )

    st.write(
        f"Excel: `{EXCEL}`"
    )

    st.write(
        f"Salida: `{SALIDA}`"
    )

    if st.button(
        "Generar JSON RAG",
        type="primary",
    ):

        try:

            registros = generar_rag()

            st.success(
                f"JSON generado correctamente. "
                f"Fotografías incluidas: "
                f"{len(registros)}"
            )

        except Exception as error:

            st.error(
                f"Error al generar el JSON: "
                f"{error}"
            )