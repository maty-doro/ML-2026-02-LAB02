from __future__ import annotations

import os
import warnings
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

DATA_DIR = RAIZ / "data"
DIR_RESULTADOS = DATA_DIR / "resultados"
DIR_MODELOS = DATA_DIR / "modelos"
DIR_FIGURAS = RAIZ / "figuras"

_cache = os.getenv("SKLEARN_DATA_HOME", "data/cache").strip() or "data/cache"
DIR_CACHE = Path(_cache) if Path(_cache).is_absolute() else RAIZ / _cache

# EDITABLE (informe): semilla y proporción de TEST. El enunciado exige 42 y 0.25.
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.25"))

# EDITABLE (informe): procesos en paralelo de GridSearchCV y RandomizedSearchCV.
# El apéndice C usa 1. Con 4 hilos (i5-7300HQ) los tiempos bajan ~3x; la semilla
# garantiza los mismos resultados. Cambiar también en .env: N_JOBS=2
# Indique el valor usado en la tabla de equipo y versiones del informe.
N_JOBS = 3 #max(1, int(os.getenv("N_JOBS", "4")))

# EDITABLE (informe): protocolo de validación. El enunciado fija 3 folds y 6 candidatos.
N_FOLDS = 3
N_ITER_RANDOM = 6

# EDITABLE (informe): dimensiones fijas de las representaciones.
# PCA(D_PCA); LDA(min(D_LDA_MAX, C-1)); Fisherfaces = PCA(D_PCA_FISHERFACES) -> LDA(min(D_LDA_MAX, C-1)).
D_PCA = 20
D_LDA_MAX = 20
D_PCA_FISHERFACES = 100

# EDITABLE (informe): selección de identidades de LFW.
LFW_MIN_FOTOS = 20
LFW_MAX_IDENTIDADES = 50
LFW_RESIZE = 0.5

DATASETS = ("olivetti", "lfw")
EMBEDDINGS = ("pca", "lda", "fisherfaces")
ALGORITMOS = ("rf", "ada", "gb")
BUSQUEDAS = ("grid", "random")

NOMBRES_DATASET = {"olivetti": "Olivetti", "lfw": "LFW"}
NOMBRES_EMBEDDING = {"pca": "PCA", "lda": "LDA", "fisherfaces": "Fisherfaces"}
NOMBRES_EMBEDDING_CORTO = {"pca": "PCA", "lda": "LDA", "fisherfaces": "Fisher"}
NOMBRES_ALGORITMO = {"rf": "Random Forest", "ada": "AdaBoost", "gb": "Gradient Boosting"}
NOMBRES_ALGORITMO_CORTO = {"rf": "RF", "ada": "Ada", "gb": "GB"}
NOMBRES_BUSQUEDA = {"grid": "Grid", "random": "Random"}

_AVISO_LDA = "ignore:Variables are collinear:UserWarning"
os.environ["PYTHONWARNINGS"] = ",".join(
    filter(None, [os.environ.get("PYTHONWARNINGS"), _AVISO_LDA])
)
warnings.filterwarnings("ignore", message="Variables are collinear", category=UserWarning)


def clave_busqueda(dataset: str, embedding: str, algoritmo: str, busqueda: str) -> str:
    return f"{dataset}_{embedding}_{algoritmo}_{busqueda}"


def ruta_modelo(dataset: str, embedding: str, algoritmo: str, busqueda: str) -> Path:
    return DIR_MODELOS / f"{clave_busqueda(dataset, embedding, algoritmo, busqueda)}.joblib"


def dir_resultados_dataset(dataset: str) -> Path:
    return DIR_RESULTADOS / dataset


def asegurar_directorios() -> None:
    for ruta in (DIR_CACHE, DIR_MODELOS, DIR_RESULTADOS, DIR_FIGURAS):
        ruta.mkdir(parents=True, exist_ok=True)
