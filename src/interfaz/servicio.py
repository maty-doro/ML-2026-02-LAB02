"""Reconocimiento con los pipelines ya entrenados. No se reajusta nada."""

from __future__ import annotations

from collections import OrderedDict

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DIR_RESULTADOS,
    RANDOM_STATE,
    TEST_SIZE,
    asegurar_directorios,
    ruta_modelo,
)
from src.datos import CARGADORES, DivisorEstratificado
from src.ensambles import FabricaEnsambles
from src.modelos import ConjuntoRostros, Particion, Prediccion

MAX_MODELOS_EN_MEMORIA = 3


class ModeloNoEntrenado(FileNotFoundError):
    pass


class ServicioReconocimiento:
    def __init__(self, dataset: str) -> None:
        if dataset not in CARGADORES:
            raise ValueError(f"Base desconocida: {dataset}")
        asegurar_directorios()
        self.dataset = dataset
        self.conjunto: ConjuntoRostros = CARGADORES[dataset]().cargar()
        self.particion: Particion = DivisorEstratificado().dividir(self.conjunto)
        self.fabrica_ensambles = FabricaEnsambles()
        self._modelos: OrderedDict[tuple, dict] = OrderedDict()
        self._predicciones: dict[tuple, np.ndarray] = {}

    def etiquetas_prueba(self) -> list[str]:
        return [
            f"Prueba {i} · {self._nombre(int(identidad))}"
            for i, identidad in enumerate(self.particion.y_test)
        ]

    def imagen_prueba(self, indice: int) -> np.ndarray:
        self._exigir_indice(indice)
        return self.particion.images_test[indice]

    def aciertos_prueba(self, embedding: str, algoritmo: str, busqueda: str) -> np.ndarray:
        clave = (embedding, algoritmo, busqueda)
        if clave not in self._predicciones:
            pipeline = self._cargar(*clave)["pipeline"]
            self._predicciones[clave] = np.asarray(pipeline.predict(self.particion.X_test))
        return self._predicciones[clave] == self.particion.y_test

    def metricas(self, embedding: str, algoritmo: str, busqueda: str) -> dict | None:
        ruta = DIR_RESULTADOS / "resumen_busquedas.csv"
        if not ruta.exists():
            return None
        tabla = pd.read_csv(ruta)
        fila = tabla[
            (tabla["dataset"] == self.dataset)
            & (tabla["embedding"] == embedding)
            & (tabla["algoritmo"] == algoritmo)
            & (tabla["busqueda"] == busqueda)
        ]
        return None if fila.empty else fila.iloc[0].to_dict()

    def predecir(self, indice: int, embedding: str, algoritmo: str, busqueda: str) -> Prediccion:
        self._exigir_indice(indice)
        pipeline = self._cargar(embedding, algoritmo, busqueda)["pipeline"]
        x = self.particion.X_test[indice : indice + 1]
        predicha = int(pipeline.predict(x)[0])
        probabilidades = np.asarray(pipeline.predict_proba(x)[0], dtype=float)
        clases = np.asarray(pipeline.classes_)
        real = int(self.particion.y_test[indice])
        orden = np.argsort(probabilidades)[::-1][:5]
        return Prediccion(
            indice=indice,
            identidad_real=real,
            identidad_predicha=predicha,
            nombre_real=self._nombre(real),
            nombre_predicho=self._nombre(predicha),
            probabilidad=float(probabilidades[clases == predicha][0]),
            acierto=predicha == real,
            top=[(self._nombre(int(clases[i])), float(probabilidades[i])) for i in orden],
            nota_probabilidad=self.fabrica_ensambles.nota_probabilidad(algoritmo),
        )

    def _cargar(self, embedding: str, algoritmo: str, busqueda: str) -> dict:
        clave = (embedding, algoritmo, busqueda)
        if clave in self._modelos:
            self._modelos.move_to_end(clave)
            return self._modelos[clave]
        ruta = ruta_modelo(self.dataset, embedding, algoritmo, busqueda)
        if not ruta.exists():
            raise ModeloNoEntrenado(
                f"Falta el pipeline entrenado ({ruta.name}). Genérelo con:\n"
                f"python main.py {self.dataset} --embeddings {embedding} "
                f"--algoritmos {algoritmo} --busquedas {busqueda}"
            )
        artefacto = joblib.load(ruta)
        self._validar(artefacto)
        self._modelos[clave] = artefacto
        while len(self._modelos) > MAX_MODELOS_EN_MEMORIA:
            self._modelos.popitem(last=False)
        return artefacto

    def _validar(self, artefacto: dict) -> None:
        mismo_split = (
            artefacto.get("random_state") == RANDOM_STATE
            and artefacto.get("test_size") == TEST_SIZE
            and np.array_equal(artefacto.get("indices_test"), self.particion.indices_test)
        )
        if not mismo_split:
            raise ValueError(
                "El pipeline guardado se entrenó con otra partición. "
                "Vuelva a ejecutar main.py con --forzar."
            )

    def _nombre(self, identidad: int) -> str:
        nombres = self.conjunto.nombres_identidades
        if 0 <= identidad < len(nombres):
            return nombres[identidad]
        return f"Identidad {identidad}"

    def _exigir_indice(self, indice: int) -> None:
        n = self.particion.images_test.shape[0]
        if indice < 0 or indice >= n:
            raise IndexError(f"La prueba {indice} no existe. Hay {n} fotografías de test.")
