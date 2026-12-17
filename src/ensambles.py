from __future__ import annotations

from math import prod

from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from src.config import ALGORITMOS, RANDOM_STATE

# EDITABLE (informe): espacios de hiperparámetros (misma cuadrícula en Grid y Random).
# El enunciado fija 12 combinaciones por ensamble; si cambia las listas, anótelo en el informe.
# Los resultados guardados se recalculan solos cuando cambia el espacio.
ESPACIOS = {
    "rf": {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_leaf": [1, 2],
    },
    "ada": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1, 1.0],
        "estimator__max_depth": [1, 2],
    },
    "gb": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [1, 2, 3],
    },
}

NOTAS_PROBABILIDAD = {
    "rf": "Random Forest: promedio de las probabilidades de cada árbol.",
    "ada": (
        "AdaBoost (SAMME): votos ponderados de los árboles, normalizados para sumar 1. "
        "No es una probabilidad calibrada."
    ),
    "gb": "Gradient Boosting: softmax de una puntuación por identidad.",
}


class FabricaEnsambles:
    def disponibles(self) -> tuple[str, ...]:
        return ALGORITMOS

    def crear(self, nombre: str) -> ClassifierMixin:
        if nombre == "rf":
            return RandomForestClassifier(
                bootstrap=True,
                max_features="sqrt",
                n_jobs=1,
                random_state=RANDOM_STATE,
            )
        if nombre == "ada":
            return AdaBoostClassifier(
                estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
            )
        if nombre == "gb":
            return GradientBoostingClassifier(
                loss="log_loss",
                subsample=1.0,
                random_state=RANDOM_STATE,
            )
        raise ValueError(f"Ensamble desconocido: {nombre}")

    def espacio(self, nombre: str) -> dict[str, list]:
        if nombre not in ESPACIOS:
            raise ValueError(f"Ensamble desconocido: {nombre}")
        return {f"clasificador__{k}": list(v) for k, v in ESPACIOS[nombre].items()}

    def n_combinaciones(self, nombre: str) -> int:
        return prod(len(v) for v in ESPACIOS[nombre].values())

    def nota_probabilidad(self, nombre: str) -> str:
        return NOTAS_PROBABILIDAD[nombre]
