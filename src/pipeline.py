from __future__ import annotations

import pandas as pd

from src.busqueda import EjecutorBusquedas
from src.config import ALGORITMOS, BUSQUEDAS, DATASETS, EMBEDDINGS, asegurar_directorios
from src.datos import CARGADORES, DivisorEstratificado
from src.figuras import Visualizador
from src.resultados import AlmacenResultados, consolidar_resultados, guardar_entorno


class PipelineExperimentos:
    def __init__(
        self,
        divisor: DivisorEstratificado | None = None,
        ejecutor: EjecutorBusquedas | None = None,
        visualizador: Visualizador | None = None,
    ) -> None:
        self.divisor = divisor or DivisorEstratificado()
        self.ejecutor = ejecutor or EjecutorBusquedas()
        self.visualizador = visualizador or Visualizador()

    def ejecutar(
        self,
        dataset: str,
        embeddings: tuple[str, ...] = EMBEDDINGS,
        algoritmos: tuple[str, ...] = ALGORITMOS,
        busquedas: tuple[str, ...] = BUSQUEDAS,
        forzar: bool = False,
    ) -> list[dict]:
        print(f"== Experimento: {dataset} ==")
        asegurar_directorios()
        guardar_entorno()
        conjunto = CARGADORES[dataset]().cargar()
        particion = self.divisor.dividir(conjunto)
        print(
            f"X {tuple(conjunto.X.shape)}  "
            f"train {tuple(particion.X_train.shape)}  "
            f"test {tuple(particion.X_test.shape)}  "
            f"identidades {conjunto.n_clases}  n_jobs {self.ejecutor.n_jobs}"
        )
        filas = self.ejecutor.ejecutar(
            conjunto, particion, AlmacenResultados(dataset),
            embeddings, algoritmos, busquedas, forzar,
        )
        self.consolidar()
        return filas

    def ejecutar_experimentos(self, **opciones) -> None:
        for dataset in DATASETS:
            self.ejecutar(dataset, **opciones)

    def consolidar(self) -> pd.DataFrame:
        resumen = consolidar_resultados()
        if resumen.empty:
            print("Todavía no hay resultados guardados.")
            return resumen
        columnas = [
            "dataset", "embedding", "algoritmo", "busqueda", "f1_cv", "de_cv",
            "f1_test", "accuracy_test", "tiempo_busqueda_s", "tiempo_prediccion_s",
        ]
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            print(resumen[columnas].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        rutas = self.visualizador.generar(resumen)
        print("Tablas en data/resultados/ y figuras:", ", ".join(r.name for r in rutas))
        return resumen
