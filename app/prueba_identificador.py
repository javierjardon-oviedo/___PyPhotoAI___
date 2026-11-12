from pathlib import Path

import pandas as pd
import streamlit as st
from openpyxl import load_workbook
from PIL import Image, ImageOps


RAIZ = Path(__file__).resolve().parent.parent
ORIGINALES = RAIZ / "imagenes" / "originales" / "pendientes"
EXCEL = RAIZ / "datos" / "PyPhotosAI.xlsx"


st.set_page_config(
    page_title="PyPhotoAI - Identificación",
    page_icon="👤",
    layout="wide",
)

st.title("PyPhotoAI")
st.subheader("Identificación de personas")


# ---------------------------------------------------------
# IMÁGENES
# ---------------------------------------------------------

@st.cache_data(show_spinner=False)
def preparar_vista_previa(
    ruta: Path,
    lado_mayor: int = 600,
) -> Image.Image:

    with Image.open(ruta) as imagen:
        imagen = ImageOps.exif_transpose(imagen).convert("RGB")

        imagen.thumbnail(
            (lado_mayor, lado_mayor),
            Image.Resampling.LANCZOS,
        )

        return imagen.copy()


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

if not imagenes_mostradas:
    if solo_pendientes and revisadas_sesion:
        st.info(
            "Todas las fotografías pendientes están revisadas "
            "en memoria. Guarda los cambios en Excel."
        )
    elif solo_pendientes:
        st.success("No hay fotografías pendientes de revisar.")
    else:
        st.info("No hay fotografías con personas.")

    st.stop()


# ---------------------------------------------------------
# CINTA DE IMÁGENES
# ---------------------------------------------------------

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
