"""Controlador del kernel cuántico («Quantum Driver»).

Es software clásico: recibe una solicitud, prepara los circuitos, los ejecuta
en el simulador que corresponda y devuelve la matriz de similitudes.
"""
import numpy as np
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

LOTE = 4000  # pares de textos por ejecución del simulador
NIVEL_OPTIMIZACION = 1      # de la adaptación del circuito al procesador
SEMILLA_TRANSPILACION = 7


class ControladorKernel:
    """Calcula las matrices de kernel que pide una ``SolicitudKernel``."""

    def __init__(self, solicitud):
        self.solicitud = solicitud
        self.azar = np.random.default_rng(solicitud.semilla)
        self.x_ent = None
        if solicitud.modo == "ruido":
            self._preparar_simulador(con_ruido=True)

    # ------------------------------------------------------------ interfaz
    def matriz_entrenamiento(self, x_ent):
        """Similitud entre todos los pares de textos de entrenamiento."""
        self.x_ent = x_ent
        if self.solicitud.modo == "ruido":
            filas, columnas = np.triu_indices(len(x_ent), k=1)
            estimada = self._ejecutar_circuitos(x_ent[filas], x_ent[columnas])
        else:
            exacta = self._fidelidades(x_ent, x_ent)
            if self.solicitud.modo == "exacto":
                return exacta
            filas, columnas = np.triu_indices(len(x_ent), k=1)
            estimada = self._muestrear(exacta[filas, columnas])
        # Cada par se mide una vez: la matriz es simétrica y su diagonal vale 1.
        matriz = np.eye(len(x_ent))
        matriz[filas, columnas] = matriz[columnas, filas] = estimada
        return matriz

    def matriz_evaluacion(self, x_nuevos):
        """Similitud entre textos nuevos (filas) y los de entrenamiento (columnas)."""
        if self.solicitud.modo == "ruido":
            filas, columnas = np.indices((len(x_nuevos), len(self.x_ent)))
            estimada = self._ejecutar_circuitos(x_nuevos[filas.ravel()], self.x_ent[columnas.ravel()])
            return estimada.reshape(filas.shape)
        exacta = self._fidelidades(x_nuevos, self.x_ent)
        return exacta if self.solicitud.modo == "exacto" else self._muestrear(exacta)

    # ------------------------------------------------- simulación exacta
    def _estados(self, x):
        circuito = self.solicitud.feature_map.circuito(self.solicitud.alfa)
        return np.array([Statevector(circuito.assign_parameters(fila)).data for fila in x])

    def _fidelidades(self, a, b):
        """K[i, j] = |<phi(b_j)|phi(a_i)>|², con vectores de estado exactos."""
        return np.abs(self._estados(a).conj() @ self._estados(b).T) ** 2

    # --------------------------------------------------- muestreo finito
    def _muestrear(self, exacta):
        """Simula medir cada circuito ``shots`` veces en un procesador sin ruido.

        El número de veces que sale 0…0 sigue una binomial con probabilidad K.
        """
        shots = self.solicitud.shots
        return self.azar.binomial(shots, np.clip(exacta, 0.0, 1.0)) / shots

    # ------------------------------------------------ simulación con Aer
    def _preparar_simulador(self, con_ruido):
        solicitud = self.solicitud
        if con_ruido:
            from qiskit_ibm_runtime import fake_provider
            procesador = getattr(fake_provider, solicitud.backend)()
            self.simulador = AerSimulator.from_backend(procesador, method="density_matrix")
        else:
            self.simulador = AerSimulator(method="statevector")
        # Un hilo por simulador: el paralelismo se hace por partición, en procesos.
        self.simulador.set_options(max_parallel_threads=1)
        adaptar = generate_preset_pass_manager(optimization_level=NIVEL_OPTIMIZACION,
                                               backend=self.simulador,
                                               seed_transpiler=SEMILLA_TRANSPILACION)
        self.circuito = adaptar.run(solicitud.feature_map.circuito_kernel(solicitud.alfa))
        self.ceros = "0" * solicitud.feature_map.qubits

    def _ejecutar_circuitos(self, x, y):
        """Ejecuta un circuito U(x)U†(y) por par y devuelve la frecuencia de 0…0."""
        valores = np.hstack([x, y])  # mismo orden que los parámetros: x[0..n-1], y[0..n-1]
        parametros = sorted(self.circuito.parameters, key=lambda p: (p.name[0], p.index))
        frecuencias = []
        for inicio in range(0, len(valores), LOTE):
            lote = valores[inicio:inicio + LOTE]
            asignacion = {p: lote[:, i].tolist() for i, p in enumerate(parametros)}
            trabajo = self.simulador.run(self.circuito, parameter_binds=[asignacion],
                                         shots=self.solicitud.shots,
                                         seed_simulator=int(self.azar.integers(2**31)))
            conteos = trabajo.result().get_counts()
            conteos = [conteos] if isinstance(conteos, dict) else conteos
            frecuencias.extend(c.get(self.ceros, 0) / self.solicitud.shots for c in conteos)
        return np.array(frecuencias)

    def comprobar_muestreo(self, x, y):
        """Devuelve K exacto y la frecuencia medida con Aer sin ruido, par a par."""
        self._preparar_simulador(con_ruido=False)
        exacta = np.abs(np.sum(self._estados(x).conj() * self._estados(y), axis=1)) ** 2
        return exacta, self._ejecutar_circuitos(x, y)

    # ------------------------------------------- interpretar la respuesta
    @staticmethod
    def corregir(matriz):
        """Deja la matriz de entrenamiento semidefinida positiva.

        Con muestreo o ruido pueden aparecer valores propios negativos, que un
        SVM no admite. Se recortan a cero. Devuelve la matriz y el menor valor
        propio original.
        """
        valores, vectores = np.linalg.eigh(matriz)
        if valores.min() >= 0:
            return matriz, float(valores.min())
        corregida = (vectores * np.clip(valores, 0, None)) @ vectores.T
        return corregida, float(valores.min())
