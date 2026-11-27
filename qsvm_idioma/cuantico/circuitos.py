"""Circuitos cuánticos del proyecto («Quantum» en el modelo Quantum-UML)."""
from dataclasses import dataclass

from qiskit.circuit.library import z_feature_map, zz_feature_map


@dataclass(frozen=True)
class FeatureMap:
    """Mapa de características: el circuito que codifica un texto en un estado."""
    nombre: str
    familia: str            # "ZZ" (con entrelazamiento) o "Z" (sin entrelazamiento)
    qubits: int
    repeticiones: int
    entrelazamiento: str | None

    @classmethod
    def desde_protocolo(cls, nombre, protocolo):
        return cls(nombre=nombre, **protocolo["feature_maps"][nombre])

    def circuito(self, alfa, prefijo="x"):
        """Circuito U(x) que codifica un texto; ``alfa`` escala todos los ángulos."""
        if self.familia == "Z":
            return z_feature_map(self.qubits, reps=self.repeticiones,
                                 alpha=alfa, parameter_prefix=prefijo)
        return zz_feature_map(self.qubits, reps=self.repeticiones,
                              entanglement=self.entrelazamiento,
                              alpha=alfa, parameter_prefix=prefijo)

    def circuito_kernel(self, alfa):
        """Circuito U(x) seguido de U†(y) y medición de todos los qubits.

        La probabilidad de medir 0…0 es la similitud K(x, y).
        """
        circuito = self.circuito(alfa, prefijo="x").compose(
            self.circuito(alfa, prefijo="y").inverse())
        circuito.measure_all()
        return circuito
