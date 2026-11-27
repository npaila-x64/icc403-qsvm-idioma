"""Solicitud de cálculo de un kernel cuántico («Quantum Request»)."""
from dataclasses import dataclass

from qsvm_idioma.cuantico.circuitos import FeatureMap

MODOS = ("exacto", "muestreo", "ruido")


@dataclass(frozen=True)
class SolicitudKernel:
    """Todo lo que el software clásico le pide a la parte cuántica."""
    feature_map: FeatureMap
    alfa: float
    modo: str = "exacto"         # "exacto", "muestreo" o "ruido"
    shots: int | None = None     # repeticiones del circuito por par de textos
    backend: str | None = None   # procesador simulado, solo en modo "ruido"
    semilla: int = 0

    def __post_init__(self):
        assert self.modo in MODOS
        assert self.modo == "exacto" or self.shots, "Con muestreo o ruido se necesitan shots"
