"""Textos, ventanas cortas y particiones."""
import csv
import math
import random

from qsvm_idioma import RAIZ


def leer_csv(ruta):
    with open(ruta, encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def escribir_csv(ruta, filas):
    with open(ruta, "w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def ventanas_validas(texto, k, fraccion_minima):
    """Secuencias de palabras completas con largo entre fraccion_minima·k y k."""
    palabras = texto.split()
    minimo = math.ceil(fraccion_minima * k)
    validas = []
    for inicio in range(len(palabras)):
        for fin in range(inicio + 1, len(palabras) + 1):
            ventana = " ".join(palabras[inicio:fin])
            if len(ventana) > k:
                break
            if len(ventana) >= minimo:
                validas.append(ventana)
    return validas


def elegir_ventana(texto, k, fraccion_minima, identificador):
    """Elige una ventana al azar; la semilla depende solo del texto y de k."""
    validas = ventanas_validas(texto, k, fraccion_minima)
    if not validas:
        return None
    return random.Random(f"ventana|{identificador}|{k}").choice(validas)


def cargar_textos():
    """Lee los 560 textos preparados (280 pares inglés–español)."""
    return leer_csv(RAIZ / "data" / "textos.csv")


def particionar(textos, semilla, pares_entrenamiento, protocolo):
    """Reparte los pares en entrenamiento, validación y prueba.

    Las dos versiones de un par quedan siempre en el mismo conjunto. El
    entrenamiento reducido toma los primeros pares del entrenamiento completo,
    así que validación y prueba no cambian entre escenarios.
    """
    tamanos = protocolo["particiones"]
    pares = sorted({fila["par"] for fila in textos})
    random.Random(semilla).shuffle(pares)
    fin_ent = tamanos["pares_entrenamiento"]
    fin_val = fin_ent + tamanos["pares_validacion"]
    grupos = {
        "entrenamiento": set(pares[:fin_ent][:pares_entrenamiento]),
        "validacion": set(pares[fin_ent:fin_val]),
        "prueba": set(pares[fin_val:]),
    }
    return {nombre: [fila for fila in textos if fila["par"] in ids]
            for nombre, ids in grupos.items()}


def columna_de_texto(ventana):
    """Nombre de la columna que contiene el texto de un escenario."""
    return "texto" if ventana is None else f"ventana_{ventana}"
