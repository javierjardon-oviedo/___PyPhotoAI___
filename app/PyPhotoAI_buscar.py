"""
PyPhotoAI - Intelligent Photo Search.

Streamlit application for querying the PyPhotoAI photo catalog using
specialized agents and structured and semantic search.

The search engine uses Microsoft Foundry Agent Framework with a triage
agent that routes each user query to the most appropriate specialist:

    STRUCTURED
        -> exact and exhaustive searches over metadata
        -> people, dates, EXIF, locations, objects and classifications
        -> queries Azure AI Search through an Azure Function

    SEMANTIC
        -> searches by meaning and visual context
        -> scenes, situations, environments and concepts
        -> retrieval through Azure AI Search Knowledge Base

    COMPLEX
        -> coordinates searches that require combining
           structured and semantic information
        -> executed only after user confirmation

The conversational flow preserves context across queries through a
persistent Handoff workflow. Responses indicate which agents were used
and allow retrieved photo thumbnails to be displayed.

General flow:

    user query
        -> Triage
        -> STRUCTURED / SEMANTIC
        -> COMPLEX when required and confirmed by the user
        -> response
"""


import asyncio
import json
import os
import re
import threading
import time

import streamlit as st

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from agent_framework import Agent, AgentResponseUpdate, Message, tool
from agent_framework.azure import AzureAISearchContextProvider
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import HandoffBuilder

from azure.identity.aio import DefaultAzureCredential
from azure.search.documents.knowledgebases.models import (
    SearchIndexKnowledgeSourceParams,
)


# =========================================================
# 1. CONFIGURACIÓN
# =========================================================

load_dotenv()

PROJECT_ENDPOINT = os.environ["AZURE_AI_PROJECT_ENDPOINT"]

MODELO_ESPECIALISTAS = os.environ[
    "PYPHOTOAI_MODELO_ESPECIALISTAS"
]

MODELO_COMPLEJO = os.environ[
    "PYPHOTOAI_MODELO_COMPLEJO"
]

MODELO_TRIAGE = os.environ[
    "PYPHOTOAI_MODELO_TRIAGE"
]

AZURE_SEARCH_ENDPOINT = os.environ[
    "AZURE_SEARCH_ENDPOINT"
]

KNOWLEDGE_BASE_NAME = os.environ[
    "AZURE_SEARCH_KNOWLEDGE_BASE_NAME"
]

KNOWLEDGE_SOURCE_NAME = os.environ.get(
    "AZURE_SEARCH_KNOWLEDGE_SOURCE_NAME",
    "ks-pyphotoai-index",
)

CONSULTAS_URL = os.environ[
    "PYPHOTOAI_CONSULTAS_URL"
]

CONSULTAS_KEY = os.environ.get(
    "PYPHOTOAI_CONSULTAS_KEY"
)

BASE_DIR = Path(__file__).resolve().parent
RAIZ = BASE_DIR.parent
PROMPTS_DIR = BASE_DIR / "prompts"
REDUCIDAS = RAIZ / "imagenes" / "reducidas" / "procesadas"


# =========================================================
# 2. PROMPTS
# =========================================================

def cargar_prompt(nombre: str) -> str:

    ruta = PROMPTS_DIR / nombre

    return ruta.read_text(
        encoding="utf-8"
    ).strip()


PROMPT_TRIAGE = cargar_prompt("triage.txt")
PROMPT_ESTRUCTURADO = cargar_prompt("estructurado.txt")
PROMPT_SEMANTICO = cargar_prompt("semantico.txt")
PROMPT_COMPLEJO = cargar_prompt("complejo.txt")


# =========================================================
# 3. HERRAMIENTA DEL AGENTE ESTRUCTURADO
# =========================================================

@tool(
    name="pyphotoai_consultas",
    description=(
        "Consulta de forma estructurada las fotografías "
        "almacenadas en PyPhotoAI."
    ),
    approval_mode="never_require",
)
def consultar_fotos(
    texto: str | None = None,
    descripcion: str | None = None,

    fecha: str | None = None,
    fecha_desde: str | None = None,
    fecha_hasta: str | None = None,

    persona: str | None = None,

    id: str | None = None,
    nombre_imagen: str | None = None,

    mes_numero: int | None = None,
    mes: str | None = None,
    dia: int | None = None,
    hora: str | None = None,

    ancho: int | None = None,
    alto: int | None = None,
    tamano: int | None = None,
    orientacion: int | None = None,

    formato: str | None = None,
    fabricante: str | None = None,
    modelo: str | None = None,

    ISO: int | None = None,
    apertura: float | None = None,
    exposicion: str | None = None,
    focal: float | None = None,

    GPS_lon: float | None = None,
    GPS_lat: float | None = None,

    tema: str | list[str] | None = None,
    actividad: str | list[str] | None = None,
    objetos: str | list[str] | None = None,

    entorno: str | None = None,
    lugar: str | None = None,

    momento_periodo_dia: str | None = None,
    momento_estacion: str | None = None,
    momento_meteorologia: str | None = None,

    personas_cantidad: int | None = None,

    personas_grupos_edad: str | list[str] | None = None,
    personas_sexo_aparente: str | list[str] | None = None,
    personas_identificacion: str | list[str] | None = None,

    personas_identificacion_completa: int | None = None,

    animales: str | list[str] | None = None,

) -> str:
    """
    Consulta la Azure Function de PyPhotoAI.

    Las fechas deben expresarse como AAAA-MM-DD.
    Los filtros se combinan mediante AND.
    """

    parametros = {
        "texto": texto,
        "descripcion": descripcion,

        "fecha": fecha,
        "fecha_desde": fecha_desde,
        "fecha_hasta": fecha_hasta,

        "persona": persona,

        "id": id,
        "nombre_imagen": nombre_imagen,

        "mes_numero": mes_numero,
        "mes": mes,
        "dia": dia,
        "hora": hora,

        "ancho": ancho,
        "alto": alto,
        "tamano": tamano,
        "orientacion": orientacion,

        "formato": formato,
        "fabricante": fabricante,
        "modelo": modelo,

        "ISO": ISO,
        "apertura": apertura,
        "exposicion": exposicion,
        "focal": focal,

        "GPS_lon": GPS_lon,
        "GPS_lat": GPS_lat,

        "tema": tema,
        "actividad": actividad,
        "objetos": objetos,

        "entorno": entorno,
        "lugar": lugar,

        "momento_periodo_dia": momento_periodo_dia,
        "momento_estacion": momento_estacion,
        "momento_meteorologia": momento_meteorologia,

        "personas_cantidad": personas_cantidad,

        "personas_grupos_edad": personas_grupos_edad,
        "personas_sexo_aparente": personas_sexo_aparente,
        "personas_identificacion": personas_identificacion,

        "personas_identificacion_completa":
            personas_identificacion_completa,

        "animales": animales,
    }

    payload = {
        nombre: valor
        for nombre, valor in parametros.items()
        if valor is not None
    }

    cuerpo = json.dumps(
        payload,
        ensure_ascii=False,
    ).encode("utf-8")

    cabeceras = {
        "Content-Type": "application/json",
    }

    if CONSULTAS_KEY:
        cabeceras["x-functions-key"] = CONSULTAS_KEY

    request = Request(
        CONSULTAS_URL,
        data=cuerpo,
        headers=cabeceras,
        method="POST",
    )

    try:

        with urlopen(
            request,
            timeout=30,
        ) as response:

            return response.read().decode(
                "utf-8"
            )

    except HTTPError as error:

        detalle = error.read().decode(
            "utf-8",
            errors="replace",
        )

        return json.dumps(
            {
                "error": "HTTPError",
                "status": error.code,
                "detalle": detalle,
            },
            ensure_ascii=False,
        )

    except URLError as error:

        return json.dumps(
            {
                "error": "URLError",
                "detalle": str(error.reason),
            },
            ensure_ascii=False,
        )


# =========================================================
# 4. FILTRO DE CANDIDATOS PARA BÚSQUEDA COMPLEJA
# =========================================================

def construir_filtro_nombres(
    nombres_imagen: list[str],
) -> str:
    """
    Construye un filtro OData duro para limitar Azure AI Search
    exclusivamente a los nombre_imagen recibidos.

    Se usa search.in por ser más eficiente que encadenar muchos
    operadores eq/or. El carácter | no es válido en nombres de
    archivo de Windows, por lo que funciona como delimitador seguro.
    """

    nombres_limpios = []
    vistos = set()

    for nombre in nombres_imagen:

        nombre = str(nombre).strip()

        if not nombre or nombre in vistos:
            continue

        vistos.add(nombre)
        nombres_limpios.append(
            nombre.replace("'", "''")
        )

    if not nombres_limpios:
        return "false"

    valores = "|".join(nombres_limpios)

    return (
        "search.in("
        "nombre_imagen, "
        f"'{valores}', "
        "'|'"
        ")"
    )


# =========================================================
# 5. FUNCIÓN AUXILIAR DE SALIDA
# =========================================================

def quitar_repeticion_exacta(texto: str) -> str:

    texto = texto.strip()

    longitud = len(texto)

    if longitud % 2 == 0:

        mitad = longitud // 2

        primera = texto[:mitad].strip()
        segunda = texto[mitad:].strip()

        if primera == segunda:
            return primera

    return texto


# =========================================================
# 6. PROCESAR UN TRAMO DEL WORKFLOW
# =========================================================

async def procesar_stream(stream):

    respuestas = {}
    solicitudes = []

    async for event in stream:

        # -------------------------------------------------
        # RESPUESTAS DE LOS AGENTES
        # -------------------------------------------------

        if event.type == "output":

            data = event.data

            if isinstance(data, AgentResponseUpdate):

                autor = data.author_name or "agente"
                response_id = data.response_id or autor
                texto = data.text or ""

                clave = (
                    autor,
                    response_id,
                )

                if clave not in respuestas:

                    respuestas[clave] = {
                        "autor": autor,
                        "texto": "",
                    }

                respuestas[clave]["texto"] += texto

        # -------------------------------------------------
        # HANDOFF ESPERANDO NUEVA ENTRADA DEL USUARIO
        # -------------------------------------------------

        elif event.type == "request_info":

            solicitudes.append(event)

    return list(respuestas.values()), solicitudes




# =========================================================
# 8. MOTOR PERSISTENTE DEL BUSCADOR
# =========================================================

class MotorBuscador:
    """Mantiene vivos los agentes durante la sesión Streamlit."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._ejecutar_loop,
            daemon=True,
        )
        self.thread.start()

        futuro = asyncio.run_coroutine_threadsafe(
            self._inicializar(),
            self.loop,
        )
        futuro.result(timeout=60)

    def _ejecutar_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _inicializar(self):

        self.credential = DefaultAzureCredential()
        await self.credential.__aenter__()

        self.client_especialistas = FoundryChatClient(
            project_endpoint=PROJECT_ENDPOINT,
            model=MODELO_ESPECIALISTAS,
            credential=self.credential,
        )

        self.client_complejo = FoundryChatClient(
            project_endpoint=PROJECT_ENDPOINT,
            model=MODELO_COMPLEJO,
            credential=self.credential,
        )

        self.client_triage = FoundryChatClient(
            project_endpoint=PROJECT_ENDPOINT,
            model=MODELO_TRIAGE,
            credential=self.credential,
        )

        self.search_provider = AzureAISearchContextProvider(
            source_id="pyphotoai_kb",
            endpoint=AZURE_SEARCH_ENDPOINT,
            credential=self.credential,
            mode="agentic",
            knowledge_base_name=KNOWLEDGE_BASE_NAME,
            knowledge_base_output_mode="extractive_data",
            retrieval_reasoning_effort="minimal",
        )
        await self.search_provider.__aenter__()

        self.estructurado = Agent(
            client=self.client_especialistas,
            name="estructurado",
            description=(
                "Especialista en búsquedas estructuradas "
                "y exactas de fotografías."
            ),
            instructions=(
                PROMPT_ESTRUCTURADO
                + "\n\nDESAMBIGUACIÓN PERSONA/LUGAR\n"
                + "Si un nombre propio puede ser tanto una persona "
                + "identificada como un lugar, no lo interpretes "
                + "automáticamente como ubicación. En expresiones "
                + "como «fotos de <nombre>», prueba primero el filtro "
                + "de persona. Si no devuelve coincidencias y el "
                + "contexto permite una interpretación geográfica, "
                + "prueba entonces el filtro de lugar. Usa lugar "
                + "directamente cuando la consulta indique de forma "
                + "explícita ubicación, por ejemplo «en <lugar>», "
                + "«ciudad», «localidad» o equivalente."
            ),
            tools=[consultar_fotos],
            require_per_service_call_history_persistence=True,
            default_options={
                "reasoning": {
                    "effort": "low"
                }
            },
        )

        self.semantico = Agent(
            client=self.client_especialistas,
            name="semantico",
            description=(
                "Especialista en búsquedas semánticas "
                "sobre fotografías."
            ),
            instructions=PROMPT_SEMANTICO,
            require_per_service_call_history_persistence=True,
            context_providers=[
                self.search_provider
            ],
            default_options={
                "reasoning": {
                    "effort": "low"
                }
            },
        )

        self.traza_herramientas = set()
        self.estado_complejo = {
            "E": 0,
            "S": 0,
            "total": 0,
        }
        self.detalle_agentes_actual = []

        def autorizar_llamada(codigo: str):

            if self.estado_complejo["total"] >= 4:
                return (
                    False,
                    "Se ha alcanzado el límite de cuatro "
                    "llamadas a especialistas.",
                )

            if self.estado_complejo[codigo] >= 2:
                return (
                    False,
                    "Se ha alcanzado el límite de dos "
                    "llamadas a este especialista.",
                )

            self.estado_complejo[codigo] += 1
            self.estado_complejo["total"] += 1
            self.traza_herramientas.add(codigo)

            return True, None

        @tool(
            name="ESTRUCTURADO",
            description=(
                "Agente ESTRUCTURADO de PyPhotoAI. "
                "Resuelve únicamente la subtarea estructurada "
                "que recibe y devuelve su resultado. "
                "Para reducir candidatos, pídele una lista "
                "exhaustiva de nombre_imagen."
            ),
            approval_mode="never_require",
        )
        async def consultar_estructurado_complejo(
            consulta: str,
        ) -> str:

            permitido, motivo = autorizar_llamada("E")

            if not permitido:
                return motivo

            resultado = await self.estructurado.run(
                consulta
            )

            texto_resultado = (
                resultado.text or ""
            ).strip()

            self.detalle_agentes_actual.append({
                "autor": "estructurado→complejo",
                "texto": texto_resultado,
            })

            return texto_resultado

        @tool(
            name="SEMANTICO",
            description=(
                "Agente SEMÁNTICO de PyPhotoAI para una "
                "búsqueda compleja. Recibe un criterio "
                "semántico y la lista cerrada de nombre_imagen "
                "obtenida previamente por ESTRUCTURADO. "
                "La búsqueda se filtra de forma dura para que "
                "no pueda recuperar fotografías fuera de esa "
                "lista."
            ),
            approval_mode="never_require",
        )
        async def consultar_semantico_complejo(
            criterio_semantico: str,
            nombres_imagen: list[str],
        ) -> str:

            permitido, motivo = autorizar_llamada("S")

            if not permitido:
                return motivo

            nombres_limpios = []

            for nombre in nombres_imagen:

                nombre = str(nombre).strip()

                if nombre:
                    nombres_limpios.append(nombre)

            nombres_limpios = list(
                dict.fromkeys(nombres_limpios)
            )

            if not nombres_limpios:
                return (
                    "No hay fotografías candidatas para "
                    "evaluar semánticamente."
                )

            filtro = construir_filtro_nombres(
                nombres_limpios
            )

            parametros_fuente = (
                SearchIndexKnowledgeSourceParams(
                    knowledge_source_name=(
                        KNOWLEDGE_SOURCE_NAME
                    ),
                    filter_add_on=filtro,
                    include_references=True,
                    include_reference_source_data=True,
                    reranker_threshold=0.0,
                )
            )

            search_provider_filtrado = (
                AzureAISearchContextProvider(
                    source_id=(
                        "pyphotoai_kb_compleja"
                    ),
                    endpoint=AZURE_SEARCH_ENDPOINT,
                    credential=self.credential,
                    mode="agentic",
                    knowledge_base_name=(
                        KNOWLEDGE_BASE_NAME
                    ),
                    knowledge_base_output_mode=(
                        "extractive_data"
                    ),
                    retrieval_reasoning_effort=(
                        "minimal"
                    ),
                    knowledge_source_params=[
                        parametros_fuente
                    ],
                )
            )

            instrucciones_filtradas = (
                PROMPT_SEMANTICO
                + "\n\nRESTRICCIÓN PARA ESTA SUBTAREA:\n"
                + "La recuperación de Azure AI Search está "
                + "filtrada a un conjunto cerrado de "
                + "fotografías. Evalúa el criterio semántico "
                + "únicamente sobre los resultados "
                + "recuperados. No añadas fotografías que no "
                + "aparezcan en esos resultados."
            )

            async with search_provider_filtrado:

                semantico_filtrado = Agent(
                    client=self.client_especialistas,
                    name="semantico_filtrado",
                    description=(
                        "Especialista semántico limitado "
                        "a una lista cerrada de fotografías."
                    ),
                    instructions=(
                        instrucciones_filtradas
                    ),
                    context_providers=[
                        search_provider_filtrado
                    ],
                    default_options={
                        "reasoning": {
                            "effort": "low"
                        }
                    },
                )

                consulta_filtrada = (
                    "Criterio semántico a evaluar: "
                    f"{criterio_semantico}\n\n"
                    "Fotografías candidatas permitidas: "
                    + ", ".join(nombres_limpios)
                )

                resultado = (
                    await semantico_filtrado.run(
                        consulta_filtrada
                    )
                )

            texto_resultado = (
                resultado.text or ""
            ).strip()

            self.detalle_agentes_actual.append({
                "autor": "semantico→complejo",
                "texto": texto_resultado,
            })

            return texto_resultado

        self.complejo = Agent(
            client=self.client_complejo,
            name="complejo",
            description=(
                "Coordina búsquedas complejas que requieren "
                "combinar los agentes estructurado y semántico."
            ),
            instructions=PROMPT_COMPLEJO,
            tools=[
                consultar_estructurado_complejo,
                consultar_semantico_complejo,
            ],
            require_per_service_call_history_persistence=False,
            default_options={
                "reasoning": {
                    "effort": "low"
                }
            },
        )

        self.triage = Agent(
            client=self.client_triage,
            name="triage",
            description=(
                "Clasifica las consultas de PyPhotoAI "
                "y las transfiere al especialista adecuado."
            ),
            instructions=PROMPT_TRIAGE,
            require_per_service_call_history_persistence=True,
            default_options={
                "reasoning": {
                    "effort": "low"
                }
            },
        )

        # -------------------------------------------------
        # WORKFLOW Handoff PERSISTENTE DURANTE LA CONVERSACIÓN
        # -------------------------------------------------
        # El mismo workflow se reutiliza entre turnos. Cuando un agente
        # devuelve request_info, la siguiente pregunta del usuario se
        # introduce como respuesta de continuación. Así Handoff conserva
        # su conversación interna entre preguntas.
        self.workflow = (
            HandoffBuilder(
                name="pyphotoai_handoff",
                participants=[
                    self.triage,
                    self.estructurado,
                    self.semantico,
                ],
            )
            .with_start_agent(self.triage)
            .add_handoff(
                self.triage,
                [
                    self.estructurado,
                    self.semantico,
                ],
            )
            .add_handoff(
                self.estructurado,
                [self.triage],
            )
            .add_handoff(
                self.semantico,
                [self.triage],
            )
            .enable_return_to_previous(False)
            .build()
        )

        self.solicitudes_pendientes = []

    def consultar(
        self,
        pregunta: str,
        lanzar_compleja: bool = False,
        contexto_conversacion: str | None = None,
    ) -> dict:

        futuro = asyncio.run_coroutine_threadsafe(
            self._consultar_async(
                pregunta,
                lanzar_compleja=lanzar_compleja,
                contexto_conversacion=contexto_conversacion,
            ),
            self.loop,
        )

        return futuro.result()

    def cancelar_consulta_pendiente(self):
        """Cierra una petición request_info pendiente sin perder el workflow."""

        futuro = asyncio.run_coroutine_threadsafe(
            self._cerrar_solicitudes_pendientes(),
            self.loop,
        )

        return futuro.result()

    async def _cerrar_solicitudes_pendientes(self):

        if not self.solicitudes_pendientes:
            return

        responses = {
            solicitud.request_id: []
            for solicitud in self.solicitudes_pendientes
        }

        stream = self.workflow.run(
            stream=True,
            responses=responses,
        )

        _, nuevas_solicitudes = await procesar_stream(stream)
        self.solicitudes_pendientes = nuevas_solicitudes

    async def _consultar_async(
        self,
        pregunta: str,
        lanzar_compleja: bool = False,
        contexto_conversacion: str | None = None,
    ) -> dict:

        self.traza_herramientas.clear()
        self.estado_complejo.update({
            "E": 0,
            "S": 0,
            "total": 0,
        })
        self.detalle_agentes_actual = []

        if lanzar_compleja:

            # COMPLEJO no es participante del Handoff. Igual que en el
            # orquestador final, tras la confirmación explícita se ejecuta
            # directamente el agente COMPLEJO con la consulta original.
            # Primero cerramos la petición de usuario que dejó pendiente
            # Triage para no bloquear el workflow conversacional.
            await self._cerrar_solicitudes_pendientes()

            consulta_compleja = pregunta

            if contexto_conversacion:
                consulta_compleja = (
                    "Contexto previo de la conversación:\n"
                    f"{contexto_conversacion}\n\n"
                    "Consulta actual:\n"
                    f"{pregunta}"
                )

            resultado_complejo = await self.complejo.run(
                consulta_compleja
            )

            texto_complejo = (
                resultado_complejo.text or ""
            ).strip()

            if texto_complejo:
                self.detalle_agentes_actual.append({
                    "autor": "complejo",
                    "texto": texto_complejo,
                })

            agentes_usados = {"C"}
            agentes_usados.update(
                self.traza_herramientas
            )

            traza = [
                agente
                for agente in ["C", "E", "S"]
                if agente in agentes_usados
            ]

            return {
                "respuesta": texto_complejo,
                "requiere_confirmacion": False,
                "traza": traza,
                "detalle": list(
                    self.detalle_agentes_actual
                ),
            }

        # -------------------------------------------------
        # CONTINUACIÓN DE LA MISMA CONVERSACIÓN HANDOFF
        # -------------------------------------------------
        if self.solicitudes_pendientes:

            responses = {
                solicitud.request_id: [
                    Message(
                        role="user",
                        contents=[pregunta],
                    )
                ]
                for solicitud in self.solicitudes_pendientes
            }

            stream = self.workflow.run(
                stream=True,
                responses=responses,
            )

        else:

            stream = self.workflow.run(
                pregunta,
                stream=True,
            )

        respuestas, solicitudes = (
            await procesar_stream(stream)
        )

        # Guardamos la petición que deja el Handoff esperando la próxima
        # intervención del usuario. Esa petición es la que mantiene vivo
        # el hilo conversacional entre preguntas.
        self.solicitudes_pendientes = solicitudes

        respuestas_limpias = []
        vistos = set()

        for respuesta in respuestas:

            autor = respuesta["autor"]
            texto = quitar_repeticion_exacta(
                respuesta["texto"]
            )

            if not texto:
                continue

            clave = (autor, texto)

            if clave in vistos:
                continue

            vistos.add(clave)
            respuestas_limpias.append({
                "autor": autor,
                "texto": texto,
            })
            self.detalle_agentes_actual.append({
                "autor": autor,
                "texto": texto,
            })

        ultimo_autor = (
            respuestas_limpias[-1]["autor"]
            if respuestas_limpias
            else None
        )
        ultimo_texto = (
            respuestas_limpias[-1]["texto"]
            if respuestas_limpias
            else ""
        )

        if (
            solicitudes
            and ultimo_autor == "triage"
            and ultimo_texto
        ):
            return {
                "respuesta": ultimo_texto,
                "requiere_confirmacion": True,
                "traza": [],
                "detalle": list(
                    self.detalle_agentes_actual
                ),
            }

        agentes_usados = set()

        for respuesta in respuestas_limpias:

            autor = respuesta["autor"].lower()

            if autor == "estructurado":
                agentes_usados.add("E")

            elif autor == "semantico":
                agentes_usados.add("S")

        respuesta_final = ultimo_texto

        for respuesta in reversed(respuestas_limpias):
            if respuesta["autor"].lower() in {
                "estructurado",
                "semantico",
            }:
                respuesta_final = respuesta["texto"]
                break

        traza = [
            agente
            for agente in ["E", "S"]
            if agente in agentes_usados
        ]

        return {
            "respuesta": respuesta_final,
            "requiere_confirmacion": False,
            "traza": traza,
            "detalle": list(
                self.detalle_agentes_actual
            ),
        }

    def cerrar(self):

        if not self.loop.is_running():
            return

        futuro = asyncio.run_coroutine_threadsafe(
            self._cerrar_async(),
            self.loop,
        )

        try:
            futuro.result(timeout=10)
        finally:
            self.loop.call_soon_threadsafe(
                self.loop.stop
            )
            self.thread.join(timeout=2)

    async def _cerrar_async(self):

        await self.search_provider.__aexit__(
            None, None, None
        )
        await self.credential.__aexit__(
            None, None, None
        )


@st.cache_resource
def obtener_motor_buscador():
    return MotorBuscador()


# =========================================================
# 9. UTILIDADES DE INTERFAZ
# =========================================================

def extraer_nombres_imagen(texto: str) -> list[str]:

    patron = (
        r"(\d{8}_\d{6}(?:\(\d+\)|~\d+)?"
        r"\.(?:jpg|jpeg|png|webp))"
    )

    encontrados = re.findall(
        patron,
        texto or "",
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


def anadir_traza(texto: str, traza: list[str]) -> str:

    if not traza:
        return texto

    return f"{texto} [{'→'.join(traza)}]"


# =========================================================
# 10. INTERFAZ STREAMLIT
# =========================================================

st.set_page_config(
    page_title="PyPhotoAI - Buscar",
    page_icon="🔎",
    layout="wide",
)

st.title("PyPhotoAI - Buscar")

if "buscador_mensajes" not in st.session_state:
    st.session_state.buscador_mensajes = []

if "buscador_pendiente" not in st.session_state:
    st.session_state.buscador_pendiente = None

if "buscador_motor_inicializado" not in st.session_state:
    st.session_state.buscador_motor_inicializado = False


def obtener_motor_para_consulta():
    with st.spinner("Inicializando buscador..." if not st.session_state.buscador_motor_inicializado else "Preparando consulta..."):
        motor = obtener_motor_buscador()
        st.session_state.buscador_motor_inicializado = True
        return motor


col1, col2 = st.columns([10, 1])





with col1:
    st.caption("Consulta tus fotografías con PyPhotoAI")

with col2:
    if st.button(
        "Nuevo chat",
        key="nueva_conversacion_buscador",
        type="primary",
    ):
        if st.session_state.buscador_motor_inicializado:
            try:
                motor = obtener_motor_buscador()
                motor.cerrar()
            except Exception:
                pass
            obtener_motor_buscador.clear()
            st.session_state.buscador_motor_inicializado = False

        st.session_state.buscador_mensajes = []
        st.session_state.buscador_pendiente = None
        st.rerun()

conversacion = st.container(
    height=500,
    border=True,
    key="conversacion_buscador",
)

with conversacion:
    for i, mensaje in enumerate(
        st.session_state.buscador_mensajes
    ):

        with st.chat_message(mensaje["role"]):

            st.markdown(mensaje["content"])

            if mensaje["role"] == "assistant":

                imagenes = mensaje.get("imagenes", [])

                if imagenes:
                    if st.button(
                        f"Mostrar imágenes ({len(imagenes)})",
                        key=f"mostrar_imgs_{i}",
                        type="primary",
                    ):
                        mostrar_miniaturas(imagenes)


def serializar_contexto(mensajes) -> str:

    lineas = []

    for mensaje in mensajes:
        role = mensaje.get("role")
        contenido = str(mensaje.get("content", "")).strip()

        if not contenido:
            continue

        if role == "user":
            lineas.append(f"Usuario: {contenido}")
        elif role == "assistant":
            lineas.append(f"Asistente: {contenido}")

    return "\n".join(lineas)


pregunta = st.chat_input(
    "Pregunta algo sobre tus fotografías...",
)

if pregunta:

    with conversacion:

        st.session_state.buscador_mensajes.append({
            "role": "user",
            "content": pregunta,
        })

        with st.chat_message("user"):
            st.markdown(pregunta)

        # -----------------------------------------------------
        # CONFIRMACIÓN DE CONSULTA COMPLEJA
        # -----------------------------------------------------
        if st.session_state.buscador_pendiente:

            pendiente = st.session_state.buscador_pendiente
            confirmacion = pregunta.strip().lower()

            if confirmacion in {"s", "si", "sí", "y", "yes"}:

                with st.chat_message("assistant"):
                    with st.spinner(
                        "Ejecutando consulta compleja..."
                    ):
                        try:
                            motor = obtener_motor_para_consulta()
                            inicio = time.perf_counter()
                            resultado = motor.consultar(
                                pendiente["pregunta"],
                                lanzar_compleja=True,
                                contexto_conversacion=(
                                    pendiente.get("contexto")
                                ),
                            )
                            segundos = (
                                time.perf_counter() - inicio
                            )

                            respuesta = anadir_traza(
                                resultado["respuesta"],
                                resultado.get("traza", []),
                            )
                            imagenes = extraer_nombres_imagen(
                                respuesta
                            )

                            st.markdown(respuesta)
                            st.caption(
                                f"Tiempo: {segundos:.2f} s"
                            )

                            st.session_state.buscador_mensajes.append({
                                "role": "assistant",
                                "content": respuesta,
                                "imagenes": imagenes,
                            })
                            st.session_state.buscador_pendiente = None
                            st.rerun()

                        except Exception as error:
                            mensaje_error = (
                                "Error al ejecutar la consulta compleja: "
                                f"{error}"
                            )
                            st.error(mensaje_error)
                            st.session_state.buscador_mensajes.append({
                                "role": "assistant",
                                "content": mensaje_error,
                                "imagenes": [],
                            })

            elif confirmacion in {"n", "no"}:

                try:
                    motor = obtener_motor_para_consulta()
                    motor.cancelar_consulta_pendiente()
                    respuesta = "Consulta cancelada."
                except Exception as error:
                    respuesta = (
                        "Error al cancelar la consulta compleja: "
                        f"{error}"
                    )

                st.session_state.buscador_mensajes.append({
                    "role": "assistant",
                    "content": respuesta,
                    "imagenes": [],
                })
                st.session_state.buscador_pendiente = None
                st.rerun()

            else:

                respuesta = "Confirma con s o n."

                with st.chat_message("assistant"):
                    st.markdown(respuesta)

                st.session_state.buscador_mensajes.append({
                    "role": "assistant",
                    "content": respuesta,
                    "imagenes": [],
                })
                st.rerun()

        # -----------------------------------------------------
        # CONSULTA NORMAL
        # -----------------------------------------------------
        else:

            with st.chat_message("assistant"):
                with st.spinner("Consultando..."):
                    try:
                        motor = obtener_motor_para_consulta()
                        inicio = time.perf_counter()
                        resultado = motor.consultar(pregunta)
                        segundos = (
                            time.perf_counter() - inicio
                        )

                        respuesta = anadir_traza(
                            resultado["respuesta"],
                            resultado.get("traza", []),
                        )
                        imagenes = extraer_nombres_imagen(
                            respuesta
                        )

                        st.markdown(respuesta)
                        st.caption(
                            f"Tiempo: {segundos:.2f} s"
                        )

                        contexto_previo = serializar_contexto(
                            st.session_state.buscador_mensajes[:-1]
                        )

                        st.session_state.buscador_mensajes.append({
                            "role": "assistant",
                            "content": respuesta,
                            "imagenes": imagenes,
                        })

                        if resultado.get(
                            "requiere_confirmacion"
                        ):
                            st.session_state.buscador_pendiente = {
                                "pregunta": pregunta,
                                "contexto": contexto_previo,
                            }

                        st.rerun()

                    except Exception as error:
                        mensaje_error = (
                            "Error al consultar el buscador: "
                            f"{error}"
                        )
                        st.error(mensaje_error)
                        st.session_state.buscador_mensajes.append({
                            "role": "assistant",
                            "content": mensaje_error,
                            "imagenes": [],
                        })
