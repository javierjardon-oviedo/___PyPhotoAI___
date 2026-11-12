import asyncio
import json
import os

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
PROMPTS_DIR = BASE_DIR / "prompts"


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
# 7. MOSTRAR RESPUESTAS
# =========================================================

def mostrar_respuestas(
    respuestas,
    ya_mostradas,
):

    ultimo_autor = None
    ultimo_texto = None

    for respuesta in respuestas:

        autor = respuesta["autor"]

        texto = quitar_repeticion_exacta(
            respuesta["texto"]
        )

        if not texto:
            continue

        clave = (
            autor,
            texto,
        )

        if clave in ya_mostradas:
            continue

        ya_mostradas.add(clave)

        print(
            f"[{autor}]: {texto}\n"
        )

        ultimo_autor = autor
        ultimo_texto = texto

    return ultimo_autor, ultimo_texto


# =========================================================
# 8. PROGRAMA PRINCIPAL
# =========================================================

async def main():

    async with DefaultAzureCredential() as credential:

        # -------------------------------------------------
        # 7.1 CLIENTES DE MODELO
        # -------------------------------------------------

        client_especialistas = FoundryChatClient(
            project_endpoint=PROJECT_ENDPOINT,
            model=MODELO_ESPECIALISTAS,
            credential=credential,
        )

        client_complejo = FoundryChatClient(
            project_endpoint=PROJECT_ENDPOINT,
            model=MODELO_COMPLEJO,
            credential=credential,
        )

        client_triage = FoundryChatClient(
            project_endpoint=PROJECT_ENDPOINT,
            model=MODELO_TRIAGE,
            credential=credential,
        )

        # -------------------------------------------------
        # 7.2 KNOWLEDGE BASE PARA EL SEMÁNTICO
        # -------------------------------------------------

        search_provider = AzureAISearchContextProvider(
            source_id="pyphotoai_kb",
            endpoint=AZURE_SEARCH_ENDPOINT,
            credential=credential,
            mode="agentic",
            knowledge_base_name=KNOWLEDGE_BASE_NAME,
            knowledge_base_output_mode="extractive_data",
            retrieval_reasoning_effort="minimal",
        )

        async with search_provider:

            # ---------------------------------------------
            # 7.3 AGENTE ESTRUCTURADO LOCAL
            # ---------------------------------------------

            estructurado = Agent(
                client=client_especialistas,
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

            # ---------------------------------------------
            # 7.4 AGENTE SEMÁNTICO LOCAL
            # ---------------------------------------------

            semantico = Agent(
                client=client_especialistas,
                name="semantico",
                description=(
                    "Especialista en búsquedas semánticas "
                    "sobre fotografías."
                ),
                instructions=PROMPT_SEMANTICO,
                require_per_service_call_history_persistence=True,
                context_providers=[
                    search_provider
                ],
                default_options={
                    "reasoning": {
                        "effort": "low"
                    }
                },
            )

            # ---------------------------------------------
            # 8.5 HERRAMIENTAS DEL COORDINADOR COMPLEJO
            # ---------------------------------------------

            # Estas estructuras permiten:
            # - mostrar la traza real C -> E -> S;
            # - imponer por código los límites definidos en el prompt:
            #   máximo 2 llamadas por especialista y 4 en total.
            traza_herramientas = set()

            estado_complejo = {
                "E": 0,
                "S": 0,
                "total": 0,
            }

            def autorizar_llamada(codigo: str):

                if estado_complejo["total"] >= 4:
                    return (
                        False,
                        "Se ha alcanzado el límite de cuatro "
                        "llamadas a especialistas.",
                    )

                if estado_complejo[codigo] >= 2:
                    return (
                        False,
                        "Se ha alcanzado el límite de dos "
                        "llamadas a este especialista.",
                    )

                estado_complejo[codigo] += 1
                estado_complejo["total"] += 1
                traza_herramientas.add(codigo)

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

                resultado = await estructurado.run(
                    consulta
                )

                texto_resultado = (
                    resultado.text or ""
                ).strip()

                # Salida intermedia útil durante las pruebas.
                print(
                    "[estructurado→complejo]: "
                    f"{texto_resultado}\n"
                )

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

                # Elimina duplicados conservando el orden.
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
                        max_output_documents=len(nombres_limpios),
                    )
                )

                search_provider_filtrado = (
                    AzureAISearchContextProvider(
                        source_id=(
                            "pyphotoai_kb_compleja"
                        ),
                        endpoint=AZURE_SEARCH_ENDPOINT,
                        credential=credential,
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
                        client=client_especialistas,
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

                # Salida intermedia útil durante las pruebas.
                print(
                    "[semantico→complejo]: "
                    f"{texto_resultado}\n"
                )

                return texto_resultado

            # ---------------------------------------------
            # 8.6 AGENTE COMPLEJO LOCAL
            # ---------------------------------------------

            complejo = Agent(
                client=client_complejo,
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
                require_per_service_call_history_persistence=True,
                default_options={
                    "reasoning": {
                        "effort": "low"
                    }
                },
            )

            # ---------------------------------------------
            # 8.7 AGENTE TRIAGE LOCAL
            # ---------------------------------------------

            triage = Agent(
                client=client_triage,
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

            # =================================================
            # 9. BUCLE DE CONSULTAS
            # =================================================

            while True:

                pregunta = input(
                    "\nConsulta (ENTER para salir): "
                ).strip()

                if not pregunta:
                    break

                print(
                    "\n--- PyPhotoAI / Handoff ---\n"
                )

                # Workflow limpio para cada consulta.
                workflow = (
                    HandoffBuilder(
                        name="pyphotoai_handoff",
                        participants=[
                            triage,
                            estructurado,
                            semantico,
                        ],
                    )
                    .with_start_agent(triage)

                    # El Handoff sólo resuelve consultas simples.
                    # Las consultas complejas se ejecutan fuera del workflow
                    # después de la confirmación explícita del usuario.
                    .add_handoff(
                        triage,
                        [
                            estructurado,
                            semantico,
                        ],
                    )

                    # Los especialistas simples vuelven al triage.
                    .add_handoff(
                        estructurado,
                        [triage],
                    )
                    .add_handoff(
                        semantico,
                        [triage],
                    )

                    .enable_return_to_previous(False)
                    .build()
                )

                ya_mostradas = set()
                agentes_usados = set()

                traza_herramientas.clear()
                estado_complejo.update(
                    {
                        "E": 0,
                        "S": 0,
                        "total": 0,
                    }
                )

                # ---------------------------------------------
                # PRIMERA EJECUCIÓN
                # ---------------------------------------------

                stream = workflow.run(
                    pregunta,
                    stream=True,
                )

                respuestas, solicitudes = (
                    await procesar_stream(stream)
                )

                ultimo_autor, ultimo_texto = (
                    mostrar_respuestas(
                        respuestas,
                        ya_mostradas,
                    )
                )

                for respuesta in respuestas:

                    autor = respuesta["autor"].lower()

                    if autor == "estructurado":
                        agentes_usados.add("E")

                    elif autor == "semantico":
                        agentes_usados.add("S")

                    elif autor == "complejo":
                        agentes_usados.add("C")

                # ---------------------------------------------
                # CONSULTA COMPLEJA:
                # CONFIRMACIÓN DEL USUARIO
                # ---------------------------------------------

                if (
                    solicitudes
                    and ultimo_autor == "triage"
                    and ultimo_texto
                ):

                    confirmacion = input(
                        "Confirmación [s/n]: "
                    ).strip()

                    if confirmacion.lower() in {
                        "s",
                        "si",
                        "sí",
                        "y",
                        "yes",
                    }:

                        agentes_usados.add("C")

                        resultado_complejo = await complejo.run(
                            pregunta
                        )

                        texto_complejo = (
                            resultado_complejo.text or ""
                        ).strip()

                        if texto_complejo:
                            print(
                                f"[complejo]: {texto_complejo}\n"
                            )

                # ---------------------------------------------
                # TRAZA
                # ---------------------------------------------

                agentes_usados.update(
                    traza_herramientas
                )

                traza = [
                    agente
                    for agente in ["C", "E", "S"]
                    if agente in agentes_usados
                ]

                if traza:
                    print(" → ".join(traza))



# =========================================================
# 10. ARRANQUE
# =========================================================

if __name__ == "__main__":
    asyncio.run(main())