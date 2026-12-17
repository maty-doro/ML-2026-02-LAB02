from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata

PAQUETES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "matplotlib",
    "streamlit",
    "psutil",
)


def _modelo_cpu() -> str:
    try:
        sistema = platform.system()
        if sistema == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as archivo:
                for linea in archivo:
                    if linea.lower().startswith("model name"):
                        return linea.split(":", 1)[1].strip()
        if sistema == "Windows":
            import winreg

            clave = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return str(winreg.QueryValueEx(clave, "ProcessorNameString")[0]).strip()
        if sistema == "Darwin":
            salida = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            )
            return salida.stdout.strip()
    except Exception:
        pass
    return platform.processor() or "desconocido"


def _ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1024**3, 2)
    except Exception:
        return None


def _version(paquete: str) -> str | None:
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return None


def describir_entorno() -> dict:
    return {
        "sistema_operativo": f"{platform.system()} {platform.release()}",
        "cpu": _modelo_cpu(),
        "hilos_logicos": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "python": sys.version.split()[0],
        "versiones": {paquete: _version(paquete) for paquete in PAQUETES},
    }
