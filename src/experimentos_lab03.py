from __future__ import annotations

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import DIR_MODELOS, DIR_RESULTADOS, RANDOM_STATE, asegurar_directorios
from src.datos.division import DivisorEstratificado
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti
from src.modelos import ConjuntoRostros


def representaciones(n_clases: int) -> dict:
    d = min(20, n_clases - 1)
    return {
        "PCA": PCA(20, svd_solver="full"),
        "LDA": LDA(n_components=d, solver="svd"),
        "Fisherfaces": Pipeline(
            [
                ("pca", PCA(100, svd_solver="full")),
                ("lda", LDA(n_components=d, solver="svd")),
            ]
        ),
    }


def modelos_y_espacios() -> tuple[dict, dict]:
    modelos = {
        "RF": RandomForestClassifier(
            bootstrap=True,
            max_features="sqrt",
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "ADA": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            random_state=RANDOM_STATE,
        ),
        "GB": GradientBoostingClassifier(
            loss="log_loss",
            subsample=1.0,
            random_state=RANDOM_STATE,
        ),
    }
    p = "clasificador__"
    espacios = {
        "RF": {
            p + "n_estimators": [100, 200],
            p + "max_depth": [10, 20, None],
            p + "min_samples_leaf": [1, 2],
        },
        "ADA": {
            p + "n_estimators": [100, 200],
            p + "learning_rate": [0.05, 0.1, 1.0],
            p + "estimator__max_depth": [1, 2],
        },
        "GB": {
            p + "n_estimators": [50, 100],
            p + "learning_rate": [0.05, 0.1],
            p + "max_depth": [1, 2, 3],
        },
    }
    return modelos, espacios


def ejecutar_base(conjunto: ConjuntoRostros) -> pd.DataFrame:
    asegurar_directorios()
    dir_res = DIR_RESULTADOS / "lab03" / conjunto.nombre
    dir_mod = DIR_MODELOS / "lab03" / conjunto.nombre
    dir_res.mkdir(parents=True, exist_ok=True)
    dir_mod.mkdir(parents=True, exist_ok=True)

    particion = DivisorEstratificado().dividir(conjunto)
    X_tr, X_te = particion.X_train, particion.X_test
    y_tr, y_te = particion.y_train, particion.y_test

    # Puedes guardar estos índices para la sección de reproducibilidad del informe
    np.savez(
        dir_res / f"{conjunto.nombre}_splits.npz",
        indices_train=particion.indices_train,
        indices_test=particion.indices_test,
    )

    cv = list(
        StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE).split(X_tr, y_tr)
    )
    comun = dict(
        cv=cv,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        refit="f1_macro",
        n_jobs=1,  # Cambia a -1 solo si tu profesor permite paralelizar la búsqueda
        return_train_score=True,
        error_score="raise",
    )

    modelos, espacios = modelos_y_espacios()
    reps = representaciones(len(set(y_tr)))
    ganadores = []

    for rep, emb in reps.items():
        for alg, clf in modelos.items():
            pipe = Pipeline([("embedding", clone(emb)), ("clasificador", clone(clf))])
            for nombre in ["Grid", "Random"]:
                bus = (
                    GridSearchCV(clone(pipe), espacios[alg], **comun)
                    if nombre == "Grid"
                    else RandomizedSearchCV(
                        clone(pipe),
                        espacios[alg],
                        n_iter=6,
                        random_state=RANDOM_STATE,
                        **comun,
                    )
                )
                t = perf_counter()
                bus.fit(X_tr, y_tr)
                segundos = perf_counter() - t
                ganadores.append((rep, alg, nombre, bus, segundos))

                pd.DataFrame(bus.cv_results_).to_csv(
                    dir_res / f"{rep}_{alg}_{nombre}_cv.csv",
                    index=False,
                )

    resumen = []
    for rep, alg, nombre, bus, segundos in ganadores:
        t = perf_counter()
        pred = bus.predict(X_te)
        t_pred = perf_counter() - t

        errores_por_id = pd.Series(y_te[y_te != pred]).value_counts().sort_index()
        errores_por_id.to_csv(
            dir_res / f"{rep}_{alg}_{nombre}_errores_id.csv",
            header=["errores"],
        )

        resumen.append(
            dict(
                dataset=conjunto.nombre,
                embedding=rep,
                algoritmo=alg,
                busqueda=nombre,
                mejores_parametros=bus.best_params_,
                f1_cv=bus.best_score_,
                de_cv=bus.cv_results_["std_test_f1_macro"][bus.best_index_],
                tiempo_busqueda_s=segundos,
                tiempo_prediccion_s=t_pred,
                accuracy_test=accuracy_score(y_te, pred),
                f1_test=f1_score(y_te, pred, average="macro", zero_division=0),
            )
        )

        joblib.dump(bus.best_estimator_, dir_mod / f"{rep}_{alg}_{nombre}.joblib")
        pd.DataFrame(confusion_matrix(y_te, pred)).to_csv(
            dir_res / f"{rep}_{alg}_{nombre}_confusion.csv",
            index=False,
        )

    df_resumen = pd.DataFrame(resumen)
    df_resumen.to_csv(dir_res / "resumen_busquedas.csv", index=False)
    print(f"== {conjunto.nombre}: 18 búsquedas guardadas en {dir_res} ==")
    return df_resumen


def ejecutar_olivetti_lab03() -> pd.DataFrame:
    return ejecutar_base(CargadorOlivetti().cargar())


def ejecutar_lfw_lab03() -> pd.DataFrame:
    return ejecutar_base(CargadorLFW().cargar())


def ejecutar_todo_lab03() -> pd.DataFrame:
    r_oli = ejecutar_olivetti_lab03()
    r_lfw = ejecutar_lfw_lab03()
    combinado = pd.concat([r_oli, r_lfw], ignore_index=True)
    combinado.to_csv(DIR_RESULTADOS / "lab03" / "resumen_global_36.csv", index=False)
    return combinado