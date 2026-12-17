#!/usr/bin/env python3
"""Interfaz web para revisar rostros de prueba con un modelo ya ajustado.

Uso (con el entorno conda activado):

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from src.config import BUSQUEDAS_LAB03, EMBEDDINGS_LAB03, ENSAMBLES_LAB03
from src.interfaz.servicio import ServicioReconocimiento

st.set_page_config(page_title="LAB03 · Ensambles y validación", layout="wide")


@st.cache_resource
def obtener_servicio() -> ServicioReconocimiento:
    return ServicioReconocimiento()


def main() -> None:
    servicio = obtener_servicio()
    st.title("Reconocimiento facial · Ensambles y validación (LAB03)")

    with st.sidebar:
        st.header("Configuración")
        dataset = st.radio(
            "Dataset",
            options=["olivetti", "lfw"],
            format_func=lambda x: "Olivetti" if x == "olivetti" else "LFW",
        )
        embedding = st.radio("Representación", options=list(EMBEDDINGS_LAB03))
        algoritmo = st.radio(
            "Ensamble",
            options=list(ENSAMBLES_LAB03),
            format_func=lambda x: {
                "RF": "Random Forest",
                "ADA": "AdaBoost",
                "GB": "Gradient Boosting",
            }[x],
        )
        busqueda = st.radio("Búsqueda", options=list(BUSQUEDAS_LAB03))

        etiquetas = servicio.etiquetas_prueba(dataset)
        indice = st.selectbox(
            "Fotografía de prueba (TEST)",
            options=range(len(etiquetas)),
            format_func=lambda i: etiquetas[i],
        )

    particion = servicio.obtener_particion(dataset)
    st.caption(
        f"Conjunto de prueba de {dataset.upper()} ({particion.images_test.shape[0]} imágenes). "
        "No participó en CV ni en el ajuste final."
    )

    try:
        prediccion = servicio.predecir(dataset, indice, embedding, algoritmo, busqueda)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    col_foto, col_res = st.columns([1, 1.4], gap="large")
    with col_foto:
        st.image(
            servicio.imagen_prueba(dataset, indice),
            caption=prediccion.nombre_real,
            clamp=True,
            width=280,
        )
    with col_res:
        if prediccion.acierto:
            st.success("Acierto: la identidad predicha coincide con la real.")
        else:
            st.error("Error: la identidad predicha no coincide con la real.")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Identidad real**\n\n{prediccion.nombre_real}")
        c2.markdown(f"**Identidad predicha**\n\n{prediccion.nombre_predicho}")
        c3.markdown(f"**Probabilidad**\n\n{prediccion.probabilidad:.1%}")
        st.caption(prediccion.nota_probabilidad)
        st.subheader("Cinco identidades más probables")
        tabla = pd.DataFrame(prediccion.top, columns=["identidad", "probabilidad"])
        st.bar_chart(tabla, x="identidad", y="probabilidad", horizontal=True, sort=False)


main()
