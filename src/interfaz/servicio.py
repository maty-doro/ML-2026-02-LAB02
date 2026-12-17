from __future__ import annotations

import joblib
import numpy as np

from src.config import asegurar_directorios, ruta_modelo_lab03
from src.datos.division import DivisorEstratificado
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti
from src.modelos import ConjuntoRostros, Particion, Prediccion


class ServicioReconocimiento:
    def __init__(self) -> None:
        asegurar_directorios()
        self._conjuntos: dict[str, ConjuntoRostros] = {}
        self._particiones: dict[str, Particion] = {}
        self._pipelines: dict[tuple[str, str, str, str], object] = {}

    def obtener_particion(self, dataset: str) -> Particion:
        if dataset not in self._particiones:
            conjunto = (
                CargadorOlivetti().cargar()
                if dataset == "olivetti"
                else CargadorLFW().cargar()
            )
            self._conjuntos[dataset] = conjunto
            self._particiones[dataset] = DivisorEstratificado().dividir(conjunto)
        return self._particiones[dataset]

    def etiquetas_prueba(self, dataset: str) -> list[str]:
        particion = self.obtener_particion(dataset)
        return [
            f"Prueba {i} · {self._nombre(dataset, int(identidad))}"
            for i, identidad in enumerate(particion.y_test)
        ]

    def imagen_prueba(self, dataset: str, indice: int) -> np.ndarray:
        particion = self.obtener_particion(dataset)
        return particion.images_test[indice]

    def predecir(
        self,
        dataset: str,
        indice: int,
        embedding: str,
        algoritmo: str,
        busqueda: str,
    ) -> Prediccion:
        particion = self.obtener_particion(dataset)
        pipe = self._cargar_pipeline(dataset, embedding, algoritmo, busqueda)

        x = particion.X_test[indice : indice + 1]
        probabilidades = np.asarray(pipe.predict_proba(x)[0], dtype=float)
        clases = np.asarray(pipe.classes_)
        ganador = int(np.argmax(probabilidades))
        predicha = int(clases[ganador])
        real = int(particion.y_test[indice])

        orden = np.argsort(probabilidades)[::-1][:5]
        top = [
            (self._nombre(dataset, int(clases[i])), float(probabilidades[i]))
            for i in orden
        ]

        return Prediccion(
            indice=indice,
            identidad_real=real,
            identidad_predicha=predicha,
            nombre_real=self._nombre(dataset, real),
            nombre_predicho=self._nombre(dataset, predicha),
            probabilidad=float(probabilidades[ganador]),
            acierto=predicha == real,
            top=top,
            nota_probabilidad=f"Pipeline {embedding} + {algoritmo} ({busqueda}) cargado desde .joblib sin reajustar.",
        )

    def _cargar_pipeline(self, dataset: str, embedding: str, algoritmo: str, busqueda: str):
        clave = (dataset, embedding, algoritmo, busqueda)
        if clave not in self._pipelines:
            ruta = ruta_modelo_lab03(dataset, embedding, algoritmo, busqueda)
            if not ruta.exists():
                raise FileNotFoundError(
                    f"No existe {ruta}. Ejecuta primero: python main.py {dataset}"
                )
            self._pipelines[clave] = joblib.load(ruta)
        return self._pipelines[clave]

    def _nombre(self, dataset: str, identidad: int) -> str:
        nombres = self._conjuntos[dataset].nombres_identidades
        if 0 <= identidad < len(nombres):
            return nombres[identidad]
        return f"Identidad {identidad}"