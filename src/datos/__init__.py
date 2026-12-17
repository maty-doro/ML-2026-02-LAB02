"""Cargadores de rostros y división estratificada."""

from src.datos.base import CargadorRostros, validar_conjunto
from src.datos.division import DivisorEstratificado
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti

CARGADORES = {"olivetti": CargadorOlivetti, "lfw": CargadorLFW}

__all__ = [
    "CARGADORES",
    "CargadorLFW",
    "CargadorOlivetti",
    "CargadorRostros",
    "DivisorEstratificado",
    "validar_conjunto",
]
