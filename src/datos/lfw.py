"""Carga de LFW: hasta 50 identidades con al menos 20 fotografías."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import fetch_lfw_people

from src.config import DIR_CACHE, LFW_MAX_IDENTIDADES, LFW_MIN_FOTOS, LFW_RESIZE
from src.datos.base import CargadorRostros, validar_conjunto
from src.modelos import ConjuntoRostros


class CargadorLFW(CargadorRostros):
    nombre = "lfw"

    def cargar(self) -> ConjuntoRostros:
        lfw = fetch_lfw_people(
            min_faces_per_person=LFW_MIN_FOTOS,
            resize=LFW_RESIZE,
            data_home=str(DIR_CACHE),
            color=False,
        )
        etiquetas, conteos = np.unique(lfw.target, return_counts=True)
        orden = np.argsort(-conteos, kind="stable")[:LFW_MAX_IDENTIDADES]
        conservar = etiquetas[orden]

        mascara = np.isin(lfw.target, conservar)
        images = lfw.images[mascara]
        X = lfw.data[mascara]
        originales, y = np.unique(lfw.target[mascara], return_inverse=True)
        nombres = [str(lfw.target_names[i]) for i in originales]

        conjunto = ConjuntoRostros(
            nombre=self.nombre,
            images=images,
            X=X,
            y=y.astype(int),
            nombres_identidades=nombres,
            alto=int(images.shape[1]),
            ancho=int(images.shape[2]),
        )
        validar_conjunto(conjunto)
        return conjunto
