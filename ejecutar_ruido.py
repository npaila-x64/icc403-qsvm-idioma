"""Repite el QSVM base con el ruido de un procesador simulado (Qiskit Aer).

Usa los hiperparámetros ya elegidos con simulación exacta, así que mide cuánto
se degrada el mismo modelo. Requiere haber corrido antes ejecutar_experimento.py.

    python ejecutar_ruido.py --resultados results/v1
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from ejecutar_experimento import preparar_particion
from qsvm_idioma import RAIZ, cargar_protocolo
from qsvm_idioma.clasico_cuantico.controlador import ControladorKernel
from qsvm_idioma.clasico_cuantico.solicitud import SolicitudKernel
from qsvm_idioma.cuantico.circuitos import FeatureMap
from qsvm_idioma.logica import clasificador
from qsvm_idioma.logica.datos import escribir_csv, leer_csv


def ejecutar_con_ruido(tarea):
    escenario, semilla, alfa, c = tarea
    protocolo = cargar_protocolo()
    ruido = protocolo["ruido"]
    opciones = protocolo["escenarios"][escenario]
    ventana = protocolo["ventana_corta"] if opciones["ventana"] else None
    feature_map = FeatureMap.desde_protocolo(ruido["configuracion"], protocolo)
    x, y, _, _ = preparar_particion(protocolo, ventana, opciones["pares_entrenamiento"],
                                    semilla, feature_map.qubits)

    exacto = ControladorKernel(SolicitudKernel(feature_map, alfa))
    k_exacta = exacto.matriz_entrenamiento(x["entrenamiento"])
    controlador = ControladorKernel(SolicitudKernel(
        feature_map, alfa, modo="ruido", shots=ruido["shots"], backend=ruido["backend"],
        semilla=ruido["semilla"] + semilla))
    k_ruidosa = controlador.matriz_entrenamiento(x["entrenamiento"])
    k_ent, valor_propio = ControladorKernel.corregir(k_ruidosa)
    medidas, _ = clasificador.evaluar(k_ent, y["entrenamiento"],
                                      controlador.matriz_evaluacion(x["prueba"]), y["prueba"], c)
    distintos = ~np.eye(len(k_exacta), dtype=bool)
    print(f"{escenario:>10} · semilla {semilla}: F1 = {medidas['f1_macro']:.3f}", flush=True)
    return {"escenario": escenario, "semilla": semilla, "modelo": f"QSVM-{feature_map.nombre}",
            "backend": ruido["backend"], "shots": ruido["shots"], "alfa": alfa, "C": c,
            "menor_valor_propio": valor_propio,
            "similitud_media_exacta": float(k_exacta[distintos].mean()),
            "similitud_media_con_ruido": float(k_ruidosa[distintos].mean()),
            "circuitos": int(distintos.sum() // 2 + len(x["prueba"]) * len(x["entrenamiento"])),
            **medidas}


def comprobar_muestreo(protocolo, pares=300):
    """Compara la binomial usada en el muestreo con circuitos reales en Aer sin ruido."""
    feature_map = FeatureMap.desde_protocolo("B", protocolo)
    x, _, _, _ = preparar_particion(protocolo, None, 90, protocolo["particiones"]["semillas"][0], 4)
    azar = np.random.default_rng(0)
    filas, columnas = azar.integers(0, len(x["entrenamiento"]), size=(2, pares))
    shots = 1024
    controlador = ControladorKernel(SolicitudKernel(feature_map, 0.5, modo="muestreo", shots=shots))
    exacta, medida = controlador.comprobar_muestreo(x["entrenamiento"][filas], x["entrenamiento"][columnas])
    desviacion = np.sqrt(np.maximum(exacta * (1 - exacta), 1e-12) / shots)
    z = (medida - exacta) / desviacion
    return {"pares": pares, "shots": shots, "alfa": 0.5,
            "error_absoluto_medio": float(np.abs(medida - exacta).mean()),
            "error_esperado_binomial": float((desviacion * np.sqrt(2 / np.pi)).mean()),
            "z_media": float(z.mean()), "z_desviacion": float(z.std()),
            "fraccion_bajo_2_sigma": float((np.abs(z) < 2).mean())}


def principal():
    analizador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analizador.add_argument("--resultados", type=Path, default=RAIZ / "results" / "v1")
    analizador.add_argument("--procesos", type=int, default=4)
    opciones = analizador.parse_args()
    carpeta = opciones.resultados.resolve()
    destino = carpeta / "ruido.csv"
    assert not destino.exists(), "Ya existe ruido.csv; no se sobrescriben resultados"
    protocolo = cargar_protocolo()
    ruido = protocolo["ruido"]

    elegidos = {(f["escenario"], int(f["semilla"])): (float(f["parametro"]), float(f["C"]))
                for f in leer_csv(carpeta / "metricas.csv")
                if f["modelo"] == f"QSVM-{ruido['configuracion']}"}
    tareas = [(e, s, *elegidos[(e, s)]) for e in ruido["escenarios"] for s in ruido["semillas_particion"]]

    comprobacion = comprobar_muestreo(protocolo)
    (carpeta / "comprobacion_muestreo.json").write_text(json.dumps(comprobacion, indent=2) + "\n")
    print("Binomial frente a Aer sin ruido:", comprobacion, flush=True)
    with ProcessPoolExecutor(opciones.procesos) as grupo:
        filas = list(grupo.map(ejecutar_con_ruido, tareas))
    escribir_csv(destino, filas)
    print(f"Resultados en {destino}")


if __name__ == "__main__":
    principal()
