from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from src.config import (
    ALGORITMOS,
    BUSQUEDAS,
    DIR_FIGURAS,
    EMBEDDINGS,
    NOMBRES_ALGORITMO,
    NOMBRES_ALGORITMO_CORTO,
    NOMBRES_BUSQUEDA,
    NOMBRES_DATASET,
    NOMBRES_EMBEDDING,
    NOMBRES_EMBEDDING_CORTO,
    dir_resultados_dataset,
)

COLORES = {"grid": "#0072B2", "random": "#E69F00"}


class Visualizador:
    def __init__(self, directorio: Path = DIR_FIGURAS) -> None:
        self.directorio = directorio
        self.directorio.mkdir(parents=True, exist_ok=True)

    def generar(self, resumen: pd.DataFrame) -> list[Path]:
        rutas: list[Path] = []
        for dataset in resumen["dataset"].unique():
            sub = resumen[resumen["dataset"] == dataset]
            rutas.append(self.grid_vs_random(sub, dataset))
            ruta = self.confusion_mejor(sub, dataset)
            if ruta is not None:
                rutas.append(ruta)
        rutas.append(self.comparacion_datasets(resumen))
        return rutas

    def grid_vs_random(self, sub: pd.DataFrame, dataset: str) -> Path:
        combos = [
            (e, a)
            for e in EMBEDDINGS
            for a in ALGORITMOS
            if ((sub["embedding"] == e) & (sub["algoritmo"] == a)).any()
        ]
        etiquetas = [
            f"{NOMBRES_EMBEDDING_CORTO[e]}\n{NOMBRES_ALGORITMO_CORTO[a]}" for e, a in combos
        ]
        x = np.arange(len(combos))
        ancho = 0.38
        fig, (ax_f1, ax_t) = plt.subplots(1, 2, figsize=(13, 4.6))
        for k, busqueda in enumerate(BUSQUEDAS):
            f1, de, tiempo = [], [], []
            for e, a in combos:
                fila = sub[
                    (sub["embedding"] == e) & (sub["algoritmo"] == a) & (sub["busqueda"] == busqueda)
                ]
                if fila.empty:
                    f1.append(np.nan)
                    de.append(0.0)
                    tiempo.append(np.nan)
                else:
                    f1.append(float(fila["f1_cv"].iloc[0]))
                    de.append(float(fila["de_cv"].iloc[0]))
                    tiempo.append(float(fila["tiempo_busqueda_s"].iloc[0]))
            desplazamiento = (k - 0.5) * ancho
            ax_f1.bar(
                x + desplazamiento, f1, ancho, yerr=de, capsize=2,
                color=COLORES[busqueda], label=NOMBRES_BUSQUEDA[busqueda],
            )
            ax_t.bar(
                x + desplazamiento, tiempo, ancho,
                color=COLORES[busqueda], label=NOMBRES_BUSQUEDA[busqueda],
            )
        ax_f1.set_ylabel("macro-F1 en CV (media ± DE)")
        ax_f1.set_ylim(0, 1.02)
        ax_f1.set_title("Calidad de la búsqueda")
        ax_t.set_ylabel("tiempo de búsqueda (s, escala log)")
        ax_t.set_yscale("log")
        ax_t.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax_t.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax_t.yaxis.set_minor_formatter(NullFormatter())
        ax_t.set_title("Costo de la búsqueda")
        for ax in (ax_f1, ax_t):
            ax.set_xticks(x, etiquetas, fontsize=8)
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend()
        fig.suptitle(f"Grid frente a Random · {NOMBRES_DATASET.get(dataset, dataset)}")
        fig.tight_layout()
        return self._guardar(fig, f"grid_vs_random_{dataset}.png")

    def comparacion_datasets(self, resumen: pd.DataFrame) -> Path:
        datasets = [d for d in NOMBRES_DATASET if d in set(resumen["dataset"])]
        fig, ejes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 3.9), squeeze=False)
        for ax, dataset in zip(ejes[0], datasets):
            sub = resumen[resumen["dataset"] == dataset]
            matriz = np.full((len(EMBEDDINGS), len(ALGORITMOS)), np.nan)
            for i, e in enumerate(EMBEDDINGS):
                for j, a in enumerate(ALGORITMOS):
                    candidatas = sub[(sub["embedding"] == e) & (sub["algoritmo"] == a)]
                    if not candidatas.empty:
                        elegida = candidatas.loc[candidatas["f1_cv"].idxmax()]
                        matriz[i, j] = elegida["f1_test"]
            ax.imshow(matriz, vmin=0, vmax=1, cmap="Blues")
            for i in range(matriz.shape[0]):
                for j in range(matriz.shape[1]):
                    valor = matriz[i, j]
                    texto = "–" if np.isnan(valor) else f"{valor:.2f}"
                    color = "white" if (not np.isnan(valor) and valor > 0.6) else "black"
                    ax.text(j, i, texto, ha="center", va="center", color=color)
            ax.set_xticks(range(len(ALGORITMOS)), [NOMBRES_ALGORITMO[a] for a in ALGORITMOS], fontsize=8)
            ax.set_yticks(range(len(EMBEDDINGS)), [NOMBRES_EMBEDDING[e] for e in EMBEDDINGS])
            ax.set_title(NOMBRES_DATASET.get(dataset, dataset))
        fig.suptitle("macro-F1 en TEST (búsqueda con mejor F1 de CV)")
        fig.tight_layout()
        return self._guardar(fig, "comparacion_olivetti_lfw.png")

    def confusion_mejor(self, sub: pd.DataFrame, dataset: str) -> Path | None:
        mejor = sub.loc[sub["f1_cv"].idxmax()]
        ruta = dir_resultados_dataset(dataset) / "confusiones" / f"{mejor['clave']}.csv"
        if not ruta.exists():
            return None
        tabla = pd.read_csv(ruta, index_col=0)
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        imagen = ax.imshow(tabla.to_numpy(), cmap="Blues")
        ax.set_xlabel("Identidad predicha")
        ax.set_ylabel("Identidad real")
        ax.set_title(
            f"Confusión · {NOMBRES_DATASET.get(dataset, dataset)} · "
            f"{NOMBRES_EMBEDDING[mejor['embedding']]} + {NOMBRES_ALGORITMO[mejor['algoritmo']]} "
            f"({NOMBRES_BUSQUEDA[mejor['busqueda']]})\nF1 test {mejor['f1_test']:.3f}",
            fontsize=10,
        )
        fig.colorbar(imagen, ax=ax, fraction=0.046)
        fig.tight_layout()
        return self._guardar(fig, f"confusion_mejor_{dataset}.png")

    def _guardar(self, fig: plt.Figure, nombre: str) -> Path:
        ruta = self.directorio / nombre
        fig.savefig(ruta, dpi=140)
        plt.close(fig)
        return ruta
