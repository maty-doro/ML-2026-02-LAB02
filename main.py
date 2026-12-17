#!/usr/bin/env python3
"""Orquestador de experimentos (punto de entrada).

Uso (con el entorno conda activado):

    python main.py olivetti       # 18 búsquedas sobre Olivetti
    python main.py lfw            # 18 búsquedas sobre LFW
    python main.py experimentos   # Olivetti y después LFW
    python main.py resumen        # rehace tablas y figuras sin entrenar

Opciones para probar una parte (los resultados ya calculados se reutilizan):

    python main.py olivetti --embeddings pca --algoritmos rf --busquedas random
    python main.py lfw --n-jobs 2
    python main.py lfw --forzar   # recalcula aunque exista el resultado
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.busqueda import EjecutorBusquedas  # noqa: E402
from src.config import ALGORITMOS, BUSQUEDAS, EMBEDDINGS, N_JOBS  # noqa: E402
from src.pipeline import PipelineExperimentos  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ensambles y búsqueda de hiperparámetros sobre embeddings faciales (LAB03).",
    )
    parser.add_argument("etapa", choices=["olivetti", "lfw", "experimentos", "resumen"])
    parser.add_argument("--embeddings", nargs="+", choices=EMBEDDINGS, default=list(EMBEDDINGS))
    parser.add_argument("--algoritmos", nargs="+", choices=ALGORITMOS, default=list(ALGORITMOS))
    parser.add_argument("--busquedas", nargs="+", choices=BUSQUEDAS, default=list(BUSQUEDAS))
    parser.add_argument("--n-jobs", type=int, default=None, help=f"procesos en paralelo (por defecto {N_JOBS})")
    parser.add_argument("--forzar", action="store_true", help="recalcula aunque exista el resultado")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    ejecutor = EjecutorBusquedas(n_jobs=args.n_jobs if args.n_jobs and args.n_jobs > 0 else N_JOBS)
    pipeline = PipelineExperimentos(ejecutor=ejecutor)
    opciones = dict(
        embeddings=tuple(args.embeddings),
        algoritmos=tuple(args.algoritmos),
        busquedas=tuple(args.busquedas),
        forzar=args.forzar,
    )
    if args.etapa == "resumen":
        pipeline.consolidar()
    elif args.etapa == "experimentos":
        pipeline.ejecutar_experimentos(**opciones)
    else:
        pipeline.ejecutar(args.etapa, **opciones)
    if ejecutor.fallos:
        print("Búsquedas con error:", ", ".join(ejecutor.fallos))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
