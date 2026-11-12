from pathlib import Path
import json

import pandas as pd


RAIZ = Path(__file__).resolve().parent.parent

EXCEL = RAIZ / "datos" / "PyPhotosAI.xlsx"
SALIDA = RAIZ / "datos" / "rag_fotos.json"


def leer_datos():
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


def valores_parametro(
    parametros: pd.DataFrame,
    nombre_imagen: str,
    atributo: str,
    subcategoria=None,
):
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
    valores = valores_parametro(
        parametros,
        nombre_imagen,
        atributo,
        subcategoria,
    )

    return valores[0] if valores else None


def construir_texto(
    nombre_imagen: str,
    descripcion: str,
    parametros: pd.DataFrame,
):
    partes = []

    if descripcion:
        partes.append(descripcion.strip())

    tema = valores_parametro(
        parametros,
        nombre_imagen,
        "tema",
    )

    entorno = primer_valor(
        parametros,
        nombre_imagen,
        "entorno",
    )

    lugar = primer_valor(
        parametros,
        nombre_imagen,
        "lugar",
    )

    actividad = valores_parametro(
        parametros,
        nombre_imagen,
        "actividad",
    )

    objetos = valores_parametro(
        parametros,
        nombre_imagen,
        "objetos",
    )

    periodo_dia = primer_valor(
        parametros,
        nombre_imagen,
        "momento",
        "periodo_dia",
    )

    estacion = primer_valor(
        parametros,
        nombre_imagen,
        "momento",
        "estacion",
    )

    meteorologia = primer_valor(
        parametros,
        nombre_imagen,
        "momento",
        "meteorologia",
    )

    personas = valores_parametro(
        parametros,
        nombre_imagen,
        "personas",
        "identificacion",
    )

    if tema:
        partes.append(
            "Tema: " + ", ".join(tema) + "."
        )

    if entorno:
        partes.append(
            f"Entorno: {entorno}."
        )

    if lugar:
        partes.append(
            f"Lugar: {lugar}."
        )

    if actividad:
        partes.append(
            "Actividad: "
            + ", ".join(actividad)
            + "."
        )

    if periodo_dia:
        partes.append(
            f"Periodo del día: {periodo_dia}."
        )

    if estacion:
        partes.append(
            f"Estación: {estacion}."
        )

    if meteorologia:
        partes.append(
            f"Meteorología: {meteorologia}."
        )

    if personas:
        partes.append(
            "Personas identificadas: "
            + ", ".join(personas)
            + "."
        )

    if objetos:
        partes.append(
            "Objetos: "
            + ", ".join(objetos)
            + "."
        )

    return " ".join(partes)


def main():
    imagenes, parametros = leer_datos()

    registros = []

    for _, fila in imagenes.iterrows():
        nombre_imagen = fila.get("nombre_imagen")
        descripcion = fila.get("descripcion")

        if pd.isna(nombre_imagen):
            continue

        if pd.isna(descripcion):
            continue

        nombre_imagen = str(nombre_imagen).strip()
        descripcion = str(descripcion).strip()

        if not descripcion:
            continue

        texto = construir_texto(
            nombre_imagen,
            descripcion,
            parametros,
        )

        personas = valores_parametro(
            parametros,
            nombre_imagen,
            "personas",
            "identificacion",
        )

        registro = {
            "nombre_imagen": nombre_imagen,
            "texto": texto,
            "metadatos": {
                "personas": personas,
                "entorno": primer_valor(
                    parametros,
                    nombre_imagen,
                    "entorno",
                ),
                "lugar": primer_valor(
                    parametros,
                    nombre_imagen,
                    "lugar",
                ),
            },
        }

        registros.append(registro)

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

    print(f"Archivo creado: {SALIDA}")
    print(f"Fotografías incluidas: {len(registros)}")


if __name__ == "__main__":
    main()