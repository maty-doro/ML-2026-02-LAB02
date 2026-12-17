#!/usr/bin/env python3
"""Orquestador de experimentos (punto de entrada).

Uso (con el entorno conda activado):

    python main.py olivetti       # PCA y LDA sobre Olivetti; Fisherfaces avisa
    python main.py lfw            # TODO(alumno): mismo protocolo cuando exista el cargador
    python main.py experimentos   # Olivetti e intento de LFW
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite `python main.py` sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.experimentos_lab03 import (
    ejecutar_lfw_lab03,
    ejecutar_olivetti_lab03,
    ejecutar_todo_lab03
)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experimentos de ensambles y validadción de LAB03.",
    )
    parser.add_argument(
        "etapa",
        choices=["olivetti", "lfw", "experimentos"],
        help="Conjunto a evaluar. 'experimentos' corre Olivetti y LFW.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    pipeline = PipelineExperimentos()
    acciones = {
        "olivetti": ejecutar_olivetti_lab03,
        "lfw": ejecutar_lfw_lab03,
        "experimentos": ejecutar_todo_lab03,
    }
    acciones[args.etapa]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
