"""Construye el conjunto de 280 pares inglés–español desde FLORES-200.

Los primeros 150 artículos reciben el mismo par que en el Avance 1. De los 130
artículos restantes se elige al azar un par que admita ventanas cortas en
ambos idiomas.
"""
import csv
import hashlib
import io
import json
import random

from qsvm_idioma import RAIZ, cargar_protocolo
from qsvm_idioma.logica.datos import elegir_ventana, escribir_csv, leer_csv, ventanas_validas

PARES_AVANCE_1 = 150
FUENTE = RAIZ / "data" / "source"


def sha256(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def admite_ventanas(textos, datos):
    return all(ventanas_validas(texto, k, datos["fraccion_minima_ventana"])
               for texto in textos for k in datos["largos_ventana"])


def preparar():
    datos = cargar_protocolo()["datos"]
    ingles = (FUENTE / "eng_Latn.dev").read_text(encoding="utf-8").splitlines()
    espanol = (FUENTE / "spa_Latn.dev").read_text(encoding="utf-8").splitlines()
    metadatos = list(csv.DictReader(
        io.StringIO((FUENTE / "metadata_dev.tsv").read_text(encoding="utf-8")), delimiter="\t"))
    assert len(ingles) == len(espanol) == len(metadatos) == 997

    # Pares elegibles: entre 5 y 40 palabras en ambos idiomas, agrupados por artículo.
    por_articulo = {}
    for indice, (en, es, meta) in enumerate(zip(ingles, espanol, metadatos)):
        if all(datos["palabras_min"] <= len(t.split()) <= datos["palabras_max"] for t in (en, es)):
            por_articulo.setdefault(meta["URL"], []).append(indice)

    azar = random.Random(datos["semilla_muestra"])
    articulos = sorted(por_articulo)
    azar.shuffle(articulos)
    assert len(articulos) == datos["pares"]

    filas = []
    for posicion, articulo in enumerate(articulos):
        candidatos = por_articulo[articulo]
        if posicion >= PARES_AVANCE_1:
            candidatos = [i for i in candidatos if admite_ventanas((ingles[i], espanol[i]), datos)]
        indice = azar.choice(candidatos)
        for idioma, texto in (("en", ingles[indice]), ("es", espanol[indice])):
            identificador = f"dev-{indice + 1:04d}-{idioma}"
            fila = {"id": identificador, "par": f"dev-{indice + 1:04d}", "idioma": idioma,
                    "texto": texto, "articulo": articulo,
                    "dominio": metadatos[indice]["domain"], "palabras": len(texto.split())}
            for k in datos["largos_ventana"]:
                fila[f"ventana_{k}"] = elegir_ventana(
                    texto, k, datos["fraccion_minima_ventana"], identificador)
                assert fila[f"ventana_{k}"], f"Sin ventana de {k} caracteres: {identificador}"
            filas.append(fila)

    assert len(filas) == 2 * datos["pares"]
    assert len({fila["articulo"] for fila in filas}) == datos["pares"]

    # Continuidad con el Avance 1: sus 150 pares deben ser los primeros 150 de este conjunto.
    anterior = RAIZ.parent / "avance01_language_kernel" / "data" / "subset.csv"
    continuidad = None
    if anterior.exists():
        continuidad = [f["sample_id"] for f in leer_csv(anterior)] == [
            f["id"] for f in filas[:2 * PARES_AVANCE_1]]
        assert continuidad, "Los primeros 150 pares difieren de los del Avance 1"

    destino = RAIZ / "data" / "textos.csv"
    escribir_csv(destino, filas)
    (RAIZ / "data" / "manifiesto.json").write_text(json.dumps({
        "corpus": "FLORES-200, partición dev, inglés (eng_Latn) y español (spa_Latn)",
        "licencia": "CC BY-SA 4.0",
        "referencia": "https://github.com/facebookresearch/flores",
        "archivos_fuente_sha256": {r.name: sha256(r) for r in sorted(FUENTE.iterdir())},
        "pares": datos["pares"], "textos": len(filas),
        "continuidad_con_avance_1": continuidad,
        "textos_sha256": sha256(destino),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(filas)} textos de {datos['pares']} artículos guardados en {destino}")


if __name__ == "__main__":
    preparar()
