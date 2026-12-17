from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import (
    ALGORITMOS,
    BUSQUEDAS,
    DATASETS,
    DIR_MODELOS,
    DIR_RESULTADOS,
    EMBEDDINGS,
    RANDOM_STATE,
    TEST_SIZE,
    dir_resultados_dataset,
    ruta_modelo,
)
from src.entorno import describir_entorno

COLUMNAS_RESUMEN = [
    "dataset",
    "embedding",
    "algoritmo",
    "busqueda",
    "n_candidatos",
    "n_ajustes_cv",
    "mejores_parametros",
    "f1_cv",
    "de_cv",
    "accuracy_cv",
    "f1_train_cv",
    "f1_test",
    "accuracy_test",
    "tiempo_busqueda_s",
    "tiempo_refit_s",
    "tiempo_prediccion_s",
    "n_train",
    "n_test",
    "n_clases",
]


@dataclass
class MedicionTest:
    predicciones: np.ndarray
    f1_test: float
    accuracy_test: float
    tiempo_prediccion_s: float
    matriz: np.ndarray
    errores: pd.DataFrame


class Evaluador:
    def evaluar(self, busqueda, X_test, y_test, nombres: list[str]) -> MedicionTest:
        inicio = perf_counter()
        predicciones = np.asarray(busqueda.predict(X_test))
        tiempo = perf_counter() - inicio
        return MedicionTest(
            predicciones=predicciones,
            f1_test=float(f1_score(y_test, predicciones, average="macro", zero_division=0)),
            accuracy_test=float(accuracy_score(y_test, predicciones)),
            tiempo_prediccion_s=float(tiempo),
            matriz=confusion_matrix(y_test, predicciones, labels=np.arange(len(nombres))),
            errores=self._errores_por_identidad(y_test, predicciones, nombres),
        )

    @staticmethod
    def _errores_por_identidad(y_test, predicciones, nombres: list[str]) -> pd.DataFrame:
        filas = []
        for identidad, nombre in enumerate(nombres):
            reales = y_test == identidad
            n_test = int(reales.sum())
            if n_test == 0:
                continue
            falladas = reales & (predicciones != identidad)
            n_errores = int(falladas.sum())
            confundida = ""
            if n_errores:
                valores, cuentas = np.unique(predicciones[falladas], return_counts=True)
                confundida = nombres[int(valores[np.argmax(cuentas)])]
            filas.append(
                {
                    "identidad": identidad,
                    "nombre": nombre,
                    "n_test": n_test,
                    "n_errores": n_errores,
                    "recall": 1.0 - n_errores / n_test,
                    "confundida_con": confundida,
                }
            )
        return pd.DataFrame(filas)


class AlmacenResultados:
    def __init__(self, dataset: str) -> None:
        self.dataset = dataset
        base = dir_resultados_dataset(dataset)
        self.dir_cv = base / "cv_results"
        self.dir_confusion = base / "confusiones"
        self.dir_errores = base / "errores_identidad"
        self.dir_filas = base / "filas"
        self.ruta_particion = base / "particion.json"
        for ruta in (self.dir_cv, self.dir_confusion, self.dir_errores, self.dir_filas):
            ruta.mkdir(parents=True, exist_ok=True)
        DIR_MODELOS.mkdir(parents=True, exist_ok=True)

    def _ruta_fila(self, clave: str):
        return self.dir_filas / f"{clave}.json"

    def cargar_fila(self, clave: str) -> dict | None:
        ruta = self._ruta_fila(clave)
        if not ruta.exists():
            return None
        return json.loads(ruta.read_text(encoding="utf-8"))

    def vigente(self, embedding: str, algoritmo: str, busqueda: str, clave: str, firma: str) -> dict | None:
        fila = self.cargar_fila(clave)
        if fila is None or fila.get("firma") != firma:
            return None
        if not ruta_modelo(self.dataset, embedding, algoritmo, busqueda).exists():
            return None
        return fila

    def guardar_particion(self, particion, folds) -> None:
        contenido = {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "indices_train": particion.indices_train.tolist(),
            "indices_test": particion.indices_test.tolist(),
            "folds": [
                {
                    "subtrain": particion.indices_train[subtrain].tolist(),
                    "validacion": particion.indices_train[validacion].tolist(),
                }
                for subtrain, validacion in folds
            ],
        }
        self.ruta_particion.write_text(json.dumps(contenido), encoding="utf-8")

    def guardar_busqueda(self, busqueda, fila: dict, medicion: MedicionTest, meta: dict) -> None:
        clave = fila["clave"]
        nombres = meta["nombres"]
        pd.DataFrame(busqueda.cv_results_).to_csv(self.dir_cv / f"{clave}_cv.csv", index=False)
        pd.DataFrame(medicion.matriz, index=nombres, columns=nombres).to_csv(
            self.dir_confusion / f"{clave}.csv", index_label="real"
        )
        medicion.errores.assign(
            dataset=fila["dataset"],
            embedding=fila["embedding"],
            algoritmo=fila["algoritmo"],
            busqueda=fila["busqueda"],
        ).to_csv(self.dir_errores / f"{clave}.csv", index=False)
        joblib.dump(
            {
                "pipeline": busqueda.best_estimator_,
                "dataset": fila["dataset"],
                "embedding": fila["embedding"],
                "algoritmo": fila["algoritmo"],
                "busqueda": fila["busqueda"],
                "mejores_parametros": busqueda.best_params_,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "indices_train": meta["indices_train"],
                "indices_test": meta["indices_test"],
                "nombres": nombres,
                "alto": meta["alto"],
                "ancho": meta["ancho"],
            },
            ruta_modelo(fila["dataset"], fila["embedding"], fila["algoritmo"], fila["busqueda"]),
            compress=3,
        )
        self._ruta_fila(clave).write_text(
            json.dumps(fila, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def guardar_entorno() -> None:
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    (DIR_RESULTADOS / "entorno.json").write_text(
        json.dumps(describir_entorno(), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def consolidar_resultados() -> pd.DataFrame:
    filas, errores = [], []
    for dataset in DATASETS:
        base = dir_resultados_dataset(dataset)
        for ruta in sorted((base / "filas").glob("*.json")):
            filas.append(json.loads(ruta.read_text(encoding="utf-8")))
        for ruta in sorted((base / "errores_identidad").glob("*.csv")):
            errores.append(pd.read_csv(ruta))
    if not filas:
        return pd.DataFrame(columns=COLUMNAS_RESUMEN)

    orden = {
        "dataset": DATASETS,
        "embedding": EMBEDDINGS,
        "algoritmo": ALGORITMOS,
        "busqueda": BUSQUEDAS,
    }
    resumen = pd.DataFrame(filas).sort_values(
        list(orden),
        key=lambda columna: columna.map({v: i for i, v in enumerate(orden[columna.name])}),
    )
    resumen = resumen.reset_index(drop=True)
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    salida = resumen[COLUMNAS_RESUMEN].copy()
    for columna in ("f1_cv", "de_cv", "accuracy_cv", "f1_train_cv", "f1_test", "accuracy_test"):
        salida[columna] = salida[columna].round(6)
    for columna in ("tiempo_busqueda_s", "tiempo_refit_s", "tiempo_prediccion_s"):
        salida[columna] = salida[columna].round(4)
    salida.to_csv(DIR_RESULTADOS / "resumen_busquedas.csv", index=False)
    if errores:
        pd.concat(errores, ignore_index=True).to_csv(
            DIR_RESULTADOS / "errores_por_identidad.csv", index=False
        )
    return resumen
