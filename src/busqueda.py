from __future__ import annotations

import hashlib
import itertools
import json
import traceback
from time import perf_counter

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import (
    ALGORITMOS,
    BUSQUEDAS,
    EMBEDDINGS,
    N_FOLDS,
    N_ITER_RANDOM,
    N_JOBS,
    RANDOM_STATE,
    TEST_SIZE,
    clave_busqueda,
)
from src.ensambles import FabricaEnsambles
from src.modelos import ConjuntoRostros, Particion
from src.representaciones import FabricaRepresentaciones
from src.resultados import AlmacenResultados, Evaluador, MedicionTest


class EjecutorBusquedas:
    def __init__(
        self,
        representaciones: FabricaRepresentaciones | None = None,
        ensambles: FabricaEnsambles | None = None,
        evaluador: Evaluador | None = None,
        n_jobs: int = N_JOBS,
    ) -> None:
        self.representaciones = representaciones or FabricaRepresentaciones()
        self.ensambles = ensambles or FabricaEnsambles()
        self.evaluador = evaluador or Evaluador()
        self.n_jobs = n_jobs
        self.fallos: list[str] = []

    @staticmethod
    def folds(particion: Particion) -> list[tuple[np.ndarray, np.ndarray]]:
        divisor = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        return list(divisor.split(particion.X_train, particion.y_train))

    def ejecutar(
        self,
        conjunto: ConjuntoRostros,
        particion: Particion,
        almacen: AlmacenResultados,
        embeddings: tuple[str, ...] = EMBEDDINGS,
        algoritmos: tuple[str, ...] = ALGORITMOS,
        busquedas: tuple[str, ...] = BUSQUEDAS,
        forzar: bool = False,
    ) -> list[dict]:
        cv = self.folds(particion)
        almacen.guardar_particion(particion, cv)
        self._calentar()
        combinaciones = list(itertools.product(embeddings, algoritmos, busquedas))
        filas: list[dict] = []
        for numero, (embedding, algoritmo, busqueda) in enumerate(combinaciones, start=1):
            etiqueta = f"[{numero:>2}/{len(combinaciones)}] {conjunto.nombre} {embedding:11} {algoritmo:3} {busqueda:6}"
            pipe = self._pipeline(embedding, algoritmo, conjunto.n_clases)
            espacio = self.ensambles.espacio(algoritmo)
            clave = clave_busqueda(conjunto.nombre, embedding, algoritmo, busqueda)
            firma = self._firma(pipe, espacio, busqueda, particion)
            previa = None if forzar else almacen.vigente(embedding, algoritmo, busqueda, clave, firma)
            if previa is not None:
                print(f"{etiqueta} ya calculado, se reutiliza (F1 CV {previa['f1_cv']:.3f})")
                filas.append(previa)
                continue
            print(f"{etiqueta} buscando...", flush=True)
            try:
                fila = self._buscar(
                    conjunto, particion, almacen, cv, pipe, espacio,
                    embedding, algoritmo, busqueda, clave, firma,
                )
            except Exception:
                self.fallos.append(clave)
                print(f"{etiqueta} FALLÓ:\n{traceback.format_exc()}")
                continue
            filas.append(fila)
        return filas

    def _pipeline(self, embedding: str, algoritmo: str, n_clases: int) -> Pipeline:
        return Pipeline(
            [
                ("embedding", self.representaciones.crear(embedding, n_clases)),
                ("clasificador", self.ensambles.crear(algoritmo)),
            ]
        )

    def _buscar(
        self, conjunto, particion, almacen, cv, pipe, espacio,
        embedding, algoritmo, busqueda, clave, firma,
    ) -> dict:
        comun = dict(
            cv=cv,
            scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
            refit="f1_macro",
            n_jobs=self.n_jobs,
            return_train_score=True,
            error_score="raise",
        )
        if busqueda == "grid":
            buscador = GridSearchCV(clone(pipe), espacio, **comun)
        else:
            buscador = RandomizedSearchCV(
                clone(pipe), espacio, n_iter=N_ITER_RANDOM, random_state=RANDOM_STATE, **comun
            )

        inicio = perf_counter()
        buscador.fit(particion.X_train, particion.y_train)
        segundos = perf_counter() - inicio

        medicion = self.evaluador.evaluar(
            buscador, particion.X_test, particion.y_test, conjunto.nombres_identidades
        )
        fila = self._fila(
            conjunto, particion, buscador, medicion, segundos,
            embedding, algoritmo, busqueda, clave, firma,
        )
        almacen.guardar_busqueda(
            buscador,
            fila,
            medicion,
            {
                "nombres": conjunto.nombres_identidades,
                "alto": conjunto.alto,
                "ancho": conjunto.ancho,
                "indices_train": particion.indices_train,
                "indices_test": particion.indices_test,
            },
        )
        print(
            f"    F1 CV {fila['f1_cv']:.3f} ± {fila['de_cv']:.3f} | "
            f"F1 test {fila['f1_test']:.3f} | acc test {fila['accuracy_test']:.3f} | "
            f"búsqueda {segundos:.1f} s | {fila['mejores_parametros']}"
        )
        return fila

    @staticmethod
    def _fila(
        conjunto, particion, buscador, medicion: MedicionTest, segundos,
        embedding, algoritmo, busqueda, clave, firma,
    ) -> dict:
        resultados = buscador.cv_results_
        mejor = buscador.best_index_
        n_candidatos = len(resultados["params"])
        parametros = ", ".join(
            f"{nombre.replace('clasificador__', '')}={valor}"
            for nombre, valor in sorted(buscador.best_params_.items())
        )
        return {
            "clave": clave,
            "firma": firma,
            "dataset": conjunto.nombre,
            "embedding": embedding,
            "algoritmo": algoritmo,
            "busqueda": busqueda,
            "n_candidatos": n_candidatos,
            "n_ajustes_cv": n_candidatos * N_FOLDS,
            "mejores_parametros": parametros,
            "f1_cv": float(buscador.best_score_),
            "de_cv": float(resultados["std_test_f1_macro"][mejor]),
            "accuracy_cv": float(resultados["mean_test_accuracy"][mejor]),
            "f1_train_cv": float(resultados["mean_train_f1_macro"][mejor]),
            "f1_test": medicion.f1_test,
            "accuracy_test": medicion.accuracy_test,
            "tiempo_busqueda_s": float(segundos),
            "tiempo_refit_s": float(buscador.refit_time_),
            "tiempo_prediccion_s": medicion.tiempo_prediccion_s,
            "n_train": int(particion.X_train.shape[0]),
            "n_test": int(particion.X_test.shape[0]),
            "n_clases": conjunto.n_clases,
        }

    @staticmethod
    def _firma(pipe: Pipeline, espacio: dict, busqueda: str, particion: Particion) -> str:
        contenido = json.dumps(
            {
                "pipeline": repr(pipe),
                "espacio": espacio,
                "folds": N_FOLDS,
                "n_iter": N_ITER_RANDOM if busqueda == "random" else None,
                "semilla": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "n_train": int(particion.X_train.shape[0]),
                "n_test": int(particion.X_test.shape[0]),
                "n_atributos": int(particion.X_train.shape[1]),
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha1(contenido.encode("utf-8")).hexdigest()[:12]

    def _calentar(self) -> None:
        if self.n_jobs != 1:
            Parallel(n_jobs=self.n_jobs)(delayed(abs)(i) for i in range(max(self.n_jobs, 2)))
