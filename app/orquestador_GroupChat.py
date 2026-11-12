import asyncio
import os

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential

from agent_framework import Agent, AgentResponseUpdate
from agent_framework.foundry import FoundryAgent, FoundryChatClient
from agent_framework.orchestrations import GroupChatBuilder


# =========================================================
# 1. CONFIGURACIÓN
# =========================================================

load_dotenv()

PROJECT_ENDPOINT = os.environ["AZURE_AI_PROJECT_ENDPOINT"]

AGENTE_ESTRUCTURADO = "pyphotoai-buscador-estructurado"
VERSION_ESTRUCTURADO = os.environ["PYPHOTOAI_ESTRUCTURADO_VERSION"]

AGENTE_SEMANTICO = "pyphotoai-buscador-semantico"
VERSION_SEMANTICO = os.environ["PYPHOTOAI_SEMANTICO_VERSION"]

MODELO_ORQUESTADOR = "gpt-4.1-mini"


# =========================================================
# 2. FUNCIÓN AUXILIAR
# =========================================================

def quitar_repeticion_exacta(texto: str) -> str:
    """
    Elimina una repetición exacta del texto completo.

    Ejemplo:
    'Hay 28 fotos...Hay 28 fotos...'
    ->
    'Hay 28 fotos...'
    """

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
# 3. PROGRAMA PRINCIPAL
# =========================================================

async def main():

    credential = DefaultAzureCredential()

    # -----------------------------------------------------
    # 3.1 AGENTE ESTRUCTURADO EXISTENTE EN FOUNDRY
    # -----------------------------------------------------

    estructurado = FoundryAgent(
        project_endpoint=PROJECT_ENDPOINT,
        agent_name=AGENTE_ESTRUCTURADO,
        agent_version=VERSION_ESTRUCTURADO,
        credential=credential,
    )

    # -----------------------------------------------------
    # 3.2 AGENTE SEMÁNTICO EXISTENTE EN FOUNDRY
    # -----------------------------------------------------

    semantico = FoundryAgent(
        project_endpoint=PROJECT_ENDPOINT,
        agent_name=AGENTE_SEMANTICO,
        agent_version=VERSION_SEMANTICO,
        credential=credential,
    )

    # -----------------------------------------------------
    # 3.3 AGENTE ORQUESTADOR / MANAGER
    # -----------------------------------------------------

    manager = Agent(
        client=FoundryChatClient(
            project_endpoint=PROJECT_ENDPOINT,
            model=MODELO_ORQUESTADOR,
            credential=credential,
        ),
        name="orquestador",
        description="Orquestador de búsquedas de PyPhotoAI",
        instructions="""
Eres el orquestador de PyPhotoAI.

PyPhotoAI es un sistema de catalogación, análisis y recuperación de fotografías. Las consultas del usuario se refieren a imágenes almacenadas en el sistema, a su contenido visual y a sus metadatos.

Tu función es interpretar la consulta del usuario, decidir qué agente o agentes especialistas deben intervenir, coordinar su participación y devolver al usuario la información obtenida de ellos.

No realizas directamente búsquedas sobre las fotografías ni inventas resultados.

Dispones de dos agentes especialistas: ESTRUCTURADO y SEMÁNTICO.

ESTRUCTURADO

Es el especialista en búsquedas precisas y exhaustivas sobre los datos indexados de las fotografías.

Debe utilizarse para consultas relacionadas con recuentos exactos, listas completas de fotografías, personas identificadas, fechas y horas, calendario, nombres de archivo, objetos detectados, lugares, animales, tema, actividad, entorno, otros campos concretos del índice y metadatos EXIF como fabricante, modelo de cámara, ISO, apertura, exposición, focal, dimensiones, orientación o GPS.

Debe intervenir cuando la consulta requiera precisión, exhaustividad, filtros concretos o recuperación sobre campos específicos del índice.

SEMÁNTICO

Es el especialista en recuperación de fotografías por significado y contexto visual.

Debe utilizarse para consultas relacionadas con escenas, situaciones, ambientes, sensaciones, actividades, conceptos, contexto visual, relaciones semánticas, descripciones en lenguaje natural y similitud conceptual entre fotografías y situaciones descritas por el usuario.

Debe intervenir cuando la consulta requiera interpretar el significado, el contexto o la escena representada en las fotografías.

REGLAS DE ORQUESTACIÓN

1. Determina primero qué tipo de información solicita el usuario.

2. Si la consulta requiere precisión, exhaustividad, recuentos, filtros concretos o recuperación sobre campos del índice, utiliza ESTRUCTURADO.

3. Si la consulta requiere interpretar significado, contexto, ambiente, escena o similitud conceptual, utiliza SEMÁNTICO.

4. Si la consulta combina condiciones estructuradas y semánticas, utiliza ambos agentes.

5. No utilices SEMÁNTICO para sustituir una búsqueda exacta o exhaustiva.

6. No utilices ESTRUCTURADO para interpretar conceptos subjetivos, escenas o ambientes cuando sea necesaria comprensión semántica.

7. Utiliza únicamente los agentes necesarios para responder correctamente.

8. Cuando delegues una consulta, conserva toda la información relevante de la petición original. No elimines, generalices ni modifiques innecesariamente nombres propios, fechas, números, valores EXIF, nombres de archivo, objetos, lugares ni demás condiciones indicadas por el usuario.

9. Conserva el contexto de la conversación para interpretar preguntas sucesivas.

RESPUESTAS DE LOS ESPECIALISTAS

10. Considera las respuestas de los especialistas como la única fuente de información para responder al usuario.

11. No inventes fotografías, nombres de archivo, personas, lugares, fechas, metadatos, recuentos ni resultados.

12. No sustituyas los resultados obtenidos por conocimientos propios.

RESPUESTA FINAL

13. NO RESUMAS las respuestas de los especialistas.

14. NO ELIMINES información útil recuperada por ellos.

15. Conserva especialmente nombres de las fotografías, recuentos, listas, descripciones, explicaciones de relevancia, personas, fechas, objetos, lugares, metadatos y cualquier otro dato solicitado por el usuario.

16. Si interviene únicamente ESTRUCTURADO, devuelve completa su respuesta sin resumirla, reescribirla ni sustituirla por una nueva respuesta.

17. Si interviene únicamente SEMÁNTICO, devuelve completa su respuesta sin resumirla, reescribirla ni sustituirla por una nueva respuesta.

18. Si intervienen ambos agentes, conserva las aportaciones relevantes de ambos y combínalas en una única respuesta sin resumirlas.

19. Puedes reorganizar el contenido únicamente cuando sea necesario para integrar las respuestas de varios agentes.

20. Elimina sólo duplicidades evidentes.

21. Si los especialistas ofrecen información diferente o contradictoria, conserva la discrepancia y explícala. No inventes una conciliación.

22. No añadas conclusiones, interpretaciones ni datos propios que no procedan de los especialistas.

23. Cuando dispongas de información suficiente para responder, finaliza la conversación.

TRAZA DE ORQUESTACIÓN

Al final de la respuesta añade una única línea:

E si intervino únicamente ESTRUCTURADO.

S si intervino únicamente SEMÁNTICO.

ES si intervinieron ambos.
""",
    )

    # =====================================================
    # 4. BUCLE DE CONSULTAS
    # =====================================================

    while True:

        pregunta = input("\nConsulta (ENTER para salir): ").strip()

        if not pregunta:
            break

        print("\n--- PyPhotoAI ---\n")

        # Workflow nuevo para cada consulta.
        workflow = GroupChatBuilder(
            participants=[estructurado, semantico],
            orchestrator_agent=manager,
            max_rounds=4,
            intermediate_output_from=[estructurado, semantico],
        ).build()

        # Respuestas de los especialistas de esta consulta.
        respuestas_especialistas = {}

        async for event in workflow.run(pregunta, stream=True):

            # -------------------------------------------------
            # RESPUESTAS INTERMEDIAS DE LOS ESPECIALISTAS
            # -------------------------------------------------

            if event.type == "intermediate":

                data = event.data

                if isinstance(data, AgentResponseUpdate):

                    response_id = data.response_id
                    autor = data.author_name or "agente"
                    texto = data.text or ""

                    clave = (autor, response_id)

                    if clave not in respuestas_especialistas:
                        respuestas_especialistas[clave] = {
                            "autor": autor,
                            "texto": ""
                        }

                    respuestas_especialistas[clave]["texto"] += texto

            # -------------------------------------------------
            # SALIDA FINAL DEL ORQUESTADOR
            # -------------------------------------------------

            elif event.type == "output":

                # El manager termina la orquestación,
                # pero NO utilizamos su texto como respuesta.
                pass

        # =====================================================
        # 5. MOSTRAR RESULTADOS
        # =====================================================

        agentes_usados = set()

        # Evita imprimir dos veces una respuesta idéntica
        # aunque llegase con distintos response_id.
        respuestas_mostradas = set()

        for respuesta in respuestas_especialistas.values():

            autor = respuesta["autor"]

            texto = quitar_repeticion_exacta(
                respuesta["texto"]
            )

            if not texto:
                continue

            clave_respuesta = (autor, texto)

            if clave_respuesta in respuestas_mostradas:
                continue

            respuestas_mostradas.add(clave_respuesta)

            print(f"[{autor}]: {texto}\n")

            autor_normalizado = autor.lower()

            if "estructurado" in autor_normalizado:
                agentes_usados.add("E")

            if (
                "semantico" in autor_normalizado
                or "semántico" in autor_normalizado
            ):
                agentes_usados.add("S")

        # -----------------------------------------------------
        # TRAZA DE ORQUESTACIÓN
        # -----------------------------------------------------

        if "E" in agentes_usados and "S" in agentes_usados:
            print("ES")

        elif "E" in agentes_usados:
            print("E")

        elif "S" in agentes_usados:
            print("S")

        print()


# =========================================================
# 6. ARRANQUE
# =========================================================

if __name__ == "__main__":
    asyncio.run(main())