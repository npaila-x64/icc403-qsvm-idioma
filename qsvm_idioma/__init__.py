"""Clasificación de idioma con kernels cuánticos y clásicos (Avance 2, ICC403).

El paquete sigue la separación del modelo Quantum-UML del informe:

- ``logica``             lógica clásica: datos, representación y clasificador.
- ``clasico_cuantico``   frontera entre ambos mundos: solicitud y controlador.
- ``cuantico``           circuitos cuánticos.

La capa de presentación son los programas de la carpeta del experimento.
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
IDIOMAS = ["en", "es"]


def cargar_protocolo():
    """Lee la configuración fijada del experimento."""
    return json.loads((RAIZ / "protocolo.json").read_text(encoding="utf-8"))
