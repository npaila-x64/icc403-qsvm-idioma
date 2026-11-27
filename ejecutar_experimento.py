"""Ejecuta el experimento del Avance 2 con simulación exacta y muestreo finito.

Para cada escenario y partición entrena el SVM RBF y el QSVM con cada mapa de
características, elige hiperparámetros en validación y mide en prueba.

    python ejecutar_experimento.py --salida results/v1
    python ejecutar_experimento.py --piloto     # solo validación, sin tocar prueba
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from qsvm_idioma import RAIZ, cargar_protocolo
from qsvm_idioma.clasico_cuantico.controlador import ControladorKernel
from qsvm_idioma.clasico_cuantico.solicitud import SolicitudKernel
from qsvm_idioma.cuantico.circuitos import FeatureMap
from qsvm_idioma.logica import clasificador
from qsvm_idioma.logica.datos import cargar_textos, columna_de_texto, escribir_csv, particionar
from qsvm_idioma.logica.representacion import Representacion

CONJUNTOS = ("entrenamiento", "validacion", "prueba")


def preparar_particion(protocolo, ventana, pares_entrenamiento, semilla, variables):
    """Devuelve ángulos y etiquetas de cada conjunto, más datos del preprocesamiento."""
    partes = particionar(cargar_textos(), semilla, pares_entrenamiento, protocolo)
    articulos = {n: {f["articulo"] for f in filas} for n, filas in partes.items()}
    assert not (articulos["entrenamiento"] & articulos["validacion"])
    assert not (articulos["entrenamiento"] & articulos["prueba"])
    assert not (articulos["validacion"] & articulos["prueba"])
    columna = columna_de_texto(ventana)
    representacion = Representacion(variables, protocolo)
    x = {"entrenamiento": representacion.ajustar([f[columna] for f in partes["entrenamiento"]])}
    for nombre in ("validacion", "prueba"):
        x[nombre] = representacion.transformar([f[columna] for f in partes[nombre]], nombre)
    y = {n: np.array([f["idioma"] for f in filas]) for n, filas in partes.items()}
    ids = {n: [f["id"] for f in filas] for n, filas in partes.items()}
    info = {"ngramas_distintos": len(representacion.tfidf.vocabulary_),
            "varianza_explicada": float(representacion.svd.explained_variance_ratio_.sum()),
            "validacion_sin_ngramas": representacion.textos_sin_ngramas["validacion"],
            "prueba_sin_ngramas": representacion.textos_sin_ngramas["prueba"]}
    return x, y, ids, info


def ejecutar_particion(tarea):
    """Trabajo de un escenario y una partición. Devuelve filas para cada tabla."""
    escenario, ventana, pares_entrenamiento, semilla, piloto = tarea
    protocolo = cargar_protocolo()
    hiper = protocolo["hiperparametros"]
    clave = {"escenario": escenario, "semilla": semilla}
    salida = {"metricas": [], "ensayos": [], "diagnosticos": [], "muestreo": [],
              "predicciones": [], "preprocesamiento": [], "matrices": {}}

    def registrar(modelo, candidatos, x, y, ids, matriz_prueba):
        """Selección en validación, evaluación en prueba y registro de un modelo."""
        elegido, ensayos = clasificador.seleccionar(
            [(p, k["entrenamiento"], k["validacion"]) for p, k in candidatos.items()],
            y["entrenamiento"], y["validacion"], hiper["C"])
        salida["ensayos"] += [{**clave, "modelo": modelo, **e} for e in ensayos]
        for parametro, k in candidatos.items():
            salida["diagnosticos"].append({
                **clave, "modelo": modelo, "parametro": parametro,
                "elegido": parametro == elegido["parametro"],
                **clasificador.diagnostico(k["entrenamiento"], y["entrenamiento"])})
        fila = {**clave, "modelo": modelo, **elegido}
        k_ent = candidatos[elegido["parametro"]]["entrenamiento"]
        if not piloto:
            k_pru = matriz_prueba(elegido["parametro"])
            medidas, predichos = clasificador.evaluar(
                k_ent, y["entrenamiento"], k_pru, y["prueba"], elegido["C"])
            fila.update(medidas, textos_prueba=len(predichos))
            salida["predicciones"] += [
                {**clave, "modelo": modelo, "id": i, "real": r, "predicho": p}
                for i, r, p in zip(ids["prueba"], y["prueba"], predichos)]
        salida["metricas"].append(fila)
        return elegido, k_ent

    for variables in sorted({m["qubits"] for m in protocolo["feature_maps"].values()}):
        x, y, ids, info = preparar_particion(protocolo, ventana, pares_entrenamiento, semilla, variables)
        salida["preprocesamiento"].append({**clave, "variables": variables, **info})

        # --- SVM RBF: línea base clásica con las mismas variables.
        gamma = clasificador.gamma_de_referencia(x["entrenamiento"])
        candidatos = {factor: {n: clasificador.kernel_rbf(x[n], x["entrenamiento"], gamma * factor)
                               for n in ("entrenamiento", "validacion")}
                      for factor in hiper["factor_gamma"]}
        elegido, k_rbf = registrar(
            f"RBF-{variables}", candidatos, x, y, ids,
            lambda factor: clasificador.kernel_rbf(x["prueba"], x["entrenamiento"], gamma * factor))

        # --- QSVM: un kernel cuántico por cada mapa de características.
        for nombre, opciones in protocolo["feature_maps"].items():
            if opciones["qubits"] != variables:
                continue
            feature_map = FeatureMap.desde_protocolo(nombre, protocolo)
            controladores, candidatos = {}, {}
            for alfa in hiper["alfa"]:
                controlador = ControladorKernel(SolicitudKernel(feature_map, alfa))
                candidatos[alfa] = {"entrenamiento": controlador.matriz_entrenamiento(x["entrenamiento"]),
                                    "validacion": controlador.matriz_evaluacion(x["validacion"])}
                controladores[alfa] = controlador
            elegido, k_cuantico = registrar(
                f"QSVM-{nombre}", candidatos, x, y, ids,
                lambda alfa: controladores[alfa].matriz_evaluacion(x["prueba"]))

            if nombre == "B" and escenario == "base" and semilla == protocolo["particiones"]["semillas"][0]:
                orden = np.argsort(y["entrenamiento"], kind="stable")
                rejilla = np.ix_(orden, orden)
                salida["matrices"] = {"rbf": k_rbf[rejilla], "cuantico_elegido": k_cuantico[rejilla],
                                      "cuantico_alfa_2": candidatos[2.0]["entrenamiento"][rejilla],
                                      "alfa_elegido": elegido["parametro"]}

            # --- Muestreo finito: mismo modelo, kernel estimado con pocos shots.
            muestreo = protocolo["muestreo"]
            if piloto or nombre != muestreo["configuracion"] or escenario not in muestreo["escenarios"]:
                continue
            for shots in muestreo["shots"]:
                controlador = ControladorKernel(SolicitudKernel(
                    feature_map, elegido["parametro"], modo="muestreo", shots=shots,
                    semilla=muestreo["semilla"] + semilla + shots))
                k_ent, valor_propio = ControladorKernel.corregir(controlador.matriz_entrenamiento(x["entrenamiento"]))
                medidas, _ = clasificador.evaluar(
                    k_ent, y["entrenamiento"], controlador.matriz_evaluacion(x["prueba"]),
                    y["prueba"], elegido["C"])
                salida["muestreo"].append({**clave, "modelo": f"QSVM-{nombre}", "shots": shots,
                                           "alfa": elegido["parametro"], "C": elegido["C"],
                                           "menor_valor_propio": valor_propio, **medidas})
    return salida


def tareas(protocolo, piloto):
    semillas = protocolo["particiones"]["semillas"]
    if piloto:  # todos los largos candidatos, para elegir la ventana corta
        escenarios = {"base": (None, 90), "pocos_datos": (None, 10)}
        for k in protocolo["datos"]["largos_ventana"]:
            escenarios[f"k{k}"] = (k, 90)
            escenarios[f"k{k}_pocos"] = (k, 10)
    else:
        corta = protocolo["ventana_corta"]
        assert corta, "Falta fijar 'ventana_corta' en protocolo.json (ver --piloto)"
        escenarios = {n: (corta if e["ventana"] else None, e["pares_entrenamiento"])
                      for n, e in protocolo["escenarios"].items()}
    return [(n, ventana, pares, s, piloto) for n, (ventana, pares) in escenarios.items() for s in semillas]


def principal():
    analizador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analizador.add_argument("--salida", type=Path, default=RAIZ / "results" / "v1")
    analizador.add_argument("--piloto", action="store_true",
                            help="solo validación: revisa grillas y largos de ventana")
    analizador.add_argument("--procesos", type=int, default=8)
    opciones = analizador.parse_args()
    protocolo = cargar_protocolo()
    salida = RAIZ / "results" / "piloto" if opciones.piloto else opciones.salida.resolve()
    salida.mkdir(parents=True, exist_ok=opciones.piloto)  # no sobrescribe resultados

    tablas = {}
    with ProcessPoolExecutor(opciones.procesos) as grupo:
        for resultado in grupo.map(ejecutar_particion, tareas(protocolo, opciones.piloto)):
            matrices = resultado.pop("matrices")
            if matrices:
                np.savez_compressed(salida / "matrices_base_semilla_11.npz", **matrices)
            for nombre, filas in resultado.items():
                tablas.setdefault(nombre, []).extend(filas)
            ultima = resultado["metricas"][0]
            print(f"{ultima['escenario']:>14} · semilla {ultima['semilla']}", flush=True)
    for nombre, filas in tablas.items():
        if filas:
            escribir_csv(salida / f"{nombre}.csv", filas)
    (salida / "protocolo.json").write_text(json.dumps(protocolo, indent=2, ensure_ascii=False) + "\n")
    print(f"Resultados en {salida}")


if __name__ == "__main__":
    principal()
