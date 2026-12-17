from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.config import D_LDA_MAX, D_PCA, D_PCA_FISHERFACES, EMBEDDINGS


class FabricaRepresentaciones:
    def disponibles(self) -> tuple[str, ...]:
        return EMBEDDINGS

    def crear(self, nombre: str, n_clases: int) -> BaseEstimator:
        d_lda = self.dimension_lda(n_clases)
        if nombre == "pca":
            return PCA(n_components=D_PCA, svd_solver="full")
        if nombre == "lda":
            return LinearDiscriminantAnalysis(n_components=d_lda, solver="svd")
        if nombre == "fisherfaces":
            return Pipeline(
                [
                    ("pca", PCA(n_components=D_PCA_FISHERFACES, svd_solver="full")),
                    ("lda", LinearDiscriminantAnalysis(n_components=d_lda, solver="svd")),
                ]
            )
        raise ValueError(f"Embedding desconocido: {nombre}")

    @staticmethod
    def dimension_lda(n_clases: int) -> int:
        return max(1, min(D_LDA_MAX, n_clases - 1))
