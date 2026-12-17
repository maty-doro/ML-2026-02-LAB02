#!/usr/bin/env python3
"""Interfaz web para revisar rostros de prueba con un pipeline ya entrenado.

Uso (con el entorno conda activado):

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from src.config import (
    ALGORITMOS,
    BUSQUEDAS,
    DATASETS,
    EMBEDDINGS,
    NOMBRES_ALGORITMO,
    NOMBRES_BUSQUEDA,
    NOMBRES_DATASET,
    NOMBRES_EMBEDDING,
)
from src.interfaz import ModeloNoEntrenado, ServicioReconocimiento

st.set_page_config(page_title="Ensambles faciales", layout="wide")

FILTROS = {"todas": "Todas", "aciertos": "Solo aciertos", "errores": "Solo errores"}


@st.cache_resource(show_spinner="Cargando la base de datos...")
def obtener_servicio(dataset: str) -> ServicioReconocimiento:
    return ServicioReconocimiento(dataset)


def main() -> None:
    with st.sidebar:
        st.header("Modelo")
        dataset = st.radio("Base de datos", DATASETS, format_func=NOMBRES_DATASET.get)
        embedding = st.radio("Representación", EMBEDDINGS, format_func=NOMBRES_EMBEDDING.get)
        algoritmo = st.radio("Ensamble", ALGORITMOS, format_func=NOMBRES_ALGORITMO.get)
        busqueda = st.radio("Búsqueda", BUSQUEDAS, format_func=NOMBRES_BUSQUEDA.get, horizontal=True)
        filtro = st.radio("Fotografías", list(FILTROS), format_func=FILTROS.get)

    servicio = obtener_servicio(dataset)
    st.title("Reconocimiento de rostros con ensambles")
    st.caption(
        f"Cada fotografía pertenece al conjunto de prueba de {NOMBRES_DATASET[dataset]} "
        f"({servicio.particion.images_test.shape[0]} imágenes). "
        "No participó del ajuste del embedding, del clasificador ni de la búsqueda."
    )

    try:
        with st.spinner("Cargando el pipeline entrenado..."):
            aciertos = servicio.aciertos_prueba(embedding, algoritmo, busqueda)
    except ModeloNoEntrenado as error:
        st.error("Este pipeline todavía no se ha entrenado.")
        st.code(str(error).split("\n", 1)[1], language="bash")
        st.stop()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    indices = [
        i
        for i, acierto in enumerate(aciertos)
        if filtro == "todas" or (filtro == "aciertos") == bool(acierto)
    ]
    if not indices:
        st.info("No hay fotografías con ese filtro.")
        st.stop()

    etiquetas = servicio.etiquetas_prueba()
    with st.sidebar:
        indice = st.selectbox(
            f"Fotografía de prueba ({len(indices)})",
            options=indices,
            format_func=lambda i: etiquetas[i],
        )

    prediccion = servicio.predecir(indice, embedding, algoritmo, busqueda)

    columna_foto, columna_resultado = st.columns([1, 1.4], gap="large")
    with columna_foto:
        st.image(servicio.imagen_prueba(indice), caption=prediccion.nombre_real, clamp=True, width=280)
    with columna_resultado:
        if prediccion.acierto:
            st.success("El modelo identificó la cara.")
        else:
            st.error("El modelo no identificó la cara.")
        real, predicha, probabilidad = st.columns(3)
        real.markdown(f"**Identidad real**\n\n{prediccion.nombre_real}")
        predicha.markdown(f"**Identidad predicha**\n\n{prediccion.nombre_predicho}")
        probabilidad.markdown(f"**Probabilidad**\n\n{prediccion.probabilidad:.1%}")
        st.caption(prediccion.nota_probabilidad)
        st.subheader("Cinco identidades más probables")
        tabla = pd.DataFrame(prediccion.top, columns=["identidad", "probabilidad"])
        st.bar_chart(tabla, x="identidad", y="probabilidad", horizontal=True, sort=False)

    metricas = servicio.metricas(embedding, algoritmo, busqueda)
    if metricas:
        with st.expander("Resultados de esta configuración", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("macro-F1 CV", f"{metricas['f1_cv']:.3f} ± {metricas['de_cv']:.3f}")
            c2.metric("macro-F1 TEST", f"{metricas['f1_test']:.3f}")
            c3.metric("Accuracy TEST", f"{metricas['accuracy_test']:.3f}")
            c4.metric("Tiempo de búsqueda", f"{metricas['tiempo_busqueda_s']:.1f} s")
            st.caption(f"Mejores parámetros: {metricas['mejores_parametros']}")


main()
