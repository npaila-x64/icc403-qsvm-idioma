"""Convierte los resultados guardados en tablas LaTeX y figuras para el informe.

    python generar_informe.py --resultados results/v1 --destino results/v1/informe
"""
import argparse
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator
import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from qsvm_idioma import RAIZ, cargar_protocolo
from qsvm_idioma.clasico_cuantico.controlador import NIVEL_OPTIMIZACION, SEMILLA_TRANSPILACION
from qsvm_idioma.cuantico.circuitos import FeatureMap
from qsvm_idioma.logica.datos import leer_csv

ESCENARIOS = {"base": "Base", "textos_cortos": "Textos cortos",
              "pocos_datos": "Pocos datos", "combinado": "Combinado"}
MODELOS = {"RBF-4": "SVM RBF, 4 variables", "QSVM-B": r"\QSVM{} B (ZZ, 4 qubits)",
           "QSVM-Z": r"\QSVM{} Z (sin entrelazamiento)", "QSVM-R2": r"\QSVM{} R2 (2 repeticiones)",
           "RBF-8": "SVM RBF, 8 variables", "QSVM-Q8": r"\QSVM{} Q8 (ZZ, 8 qubits)"}
# Colores e identidad de cada configuración en las figuras (orden fijo).
SERIES = {"QSVM-B": ("B: ZZ, 4 qubits", "#257de0", "o"), "QSVM-Z": ("Z: sin entrelazamiento", "#f47230", "s"),
          "QSVM-R2": ("R2: 2 repeticiones", "#00b894", "^"), "QSVM-Q8": ("Q8: 8 qubits", "#f2a600", "D")}
TEXTO, TEXTO_SUAVE, REJILLA = "#191919", "#666666", "#e6e6e6"


def numero(valor, decimales=3):
    return f"{valor:.{decimales}f}".replace(".", "{,}")


def fraccion(alfa):
    """Escribe la escala de ángulos como en el informe: 1/8, 1/4, 1/2, 1, 2."""
    alfa = float(alfa)
    return str(int(alfa)) if alfa >= 1 else f"1/{int(round(1 / alfa))}"


def media_de(valores):
    return f"${numero(statistics.mean(valores))} \\pm {numero(statistics.stdev(valores))}$"


def columna(filas, campo, **filtro):
    return [float(f[campo]) for f in filas if all(f[k] == v for k, v in filtro.items())]


def tabla_por_escenario(metricas, campo):
    lineas = []
    for modelo, nombre in MODELOS.items():
        if modelo == "RBF-8":
            lineas.append(r"\midrule")
        celdas = [media_de(columna(metricas, campo, modelo=modelo, escenario=e)) for e in ESCENARIOS]
        lineas.append(f"{nombre} & " + " & ".join(celdas) + r" \\")
    return "\n".join(lineas) + "\n"


def tabla_pareada(metricas):
    lineas = []
    for cuantico, clasico in (("QSVM-B", "RBF-4"), ("QSVM-Z", "RBF-4"), ("QSVM-R2", "RBF-4"), ("QSVM-Q8", "RBF-8")):
        celdas = []
        for escenario in ESCENARIOS:
            a = columna(metricas, "f1_macro", modelo=cuantico, escenario=escenario)
            b = columna(metricas, "f1_macro", modelo=clasico, escenario=escenario)
            d = [x - y for x, y in zip(a, b)]
            signo = "+" if statistics.mean(d) >= 0.0005 else ("-" if statistics.mean(d) <= -0.0005 else "")
            celdas.append(f"${signo}{numero(abs(statistics.mean(d)))} \\pm {numero(statistics.stdev(d))}$ "
                          f"({sum(v > 0 for v in d)}/{sum(v == 0 for v in d)}/{sum(v < 0 for v in d)})")
        lineas.append(f"{cuantico.replace('QSVM-', '')} & " + " & ".join(celdas) + r" \\")
    return "\n".join(lineas) + "\n"


def tabla_muestreo_ruido(metricas, muestreo, ruido, protocolo):
    lineas = []
    for escenario in protocolo["muestreo"]["escenarios"]:
        celdas = [media_de(columna(metricas, "f1_macro", modelo="QSVM-B", escenario=escenario))]
        celdas += [media_de(columna(muestreo, "f1_macro", escenario=escenario, shots=str(s)))
                   for s in protocolo["muestreo"]["shots"]]
        celdas.append(media_de(columna(ruido, "f1_macro", escenario=escenario)))
        lineas.append(f"{ESCENARIOS[escenario]} & " + " & ".join(celdas) + r" \\")
    return "\n".join(lineas) + "\n"


def tabla_diagnosticos(diagnosticos, ensayos, escenario="base"):
    lineas = []
    semillas = sorted({f["semilla"] for f in ensayos})
    for modelo in ("QSVM-B", "QSVM-Q8"):
        for alfa in sorted({f["parametro"] for f in diagnosticos if f["modelo"] == modelo}, key=float):
            filtro = dict(modelo=modelo, escenario=escenario, parametro=alfa)
            f1 = [max(columna(ensayos, "f1_validacion", semilla=s, **filtro)) for s in semillas]
            celdas = [numero(statistics.mean(columna(diagnosticos, c, **filtro)))
                      for c in ("mediana_similitud", "similitud_mismo_idioma", "similitud_entre_idiomas")]
            lineas.append(f"{modelo.replace('QSVM-', '')} & {fraccion(alfa)} & "
                          + " & ".join(f"${c}$" for c in celdas) + f" & ${numero(statistics.mean(f1))}$" + r" \\")
        lineas.append(r"\midrule")
    return "\n".join(lineas[:-1]) + "\n"


def tabla_recursos(protocolo):
    """Tamaño del circuito U(x)U†(y), lógico y adaptado al procesador simulado."""
    from qiskit_ibm_runtime import fake_provider
    simulador = AerSimulator.from_backend(getattr(fake_provider, protocolo["ruido"]["backend"])())
    adaptar = generate_preset_pass_manager(optimization_level=NIVEL_OPTIMIZACION, backend=simulador,
                                           seed_transpiler=SEMILLA_TRANSPILACION)
    lineas, datos = [], {}
    for nombre in protocolo["feature_maps"]:
        feature_map = FeatureMap.desde_protocolo(nombre, protocolo)
        logico = feature_map.circuito_kernel(1.0)
        logico.remove_final_measurements()
        adaptado = adaptar.run(feature_map.circuito_kernel(1.0))
        adaptado.remove_final_measurements()
        dos_logico = logico.count_ops().get("cx", 0)
        dos_adaptado = sum(n for puerta, n in adaptado.count_ops().items() if puerta in ("cz", "ecr", "cx"))
        datos[nombre] = (feature_map.qubits, logico.depth(), dos_logico, adaptado.depth(), dos_adaptado)
        lineas.append(f"{nombre} & " + " & ".join(str(v) for v in datos[nombre]) + r" \\")
    return "\n".join(lineas) + "\n", datos


def estilo(eje):
    eje.spines[["top", "right"]].set_visible(False)
    eje.spines[["left", "bottom"]].set_color(REJILLA)
    eje.tick_params(colors=TEXTO_SUAVE, length=0, labelsize=8)
    eje.grid(axis="y", color=REJILLA, linewidth=0.8)
    eje.set_axisbelow(True)


def figura_alfa(ensayos, destino):
    """F1 de validación según la escala de ángulos, con el mejor C para cada escala."""
    semillas = sorted({f["semilla"] for f in ensayos})
    figura, ejes = plt.subplots(1, 2, figsize=(6.3, 2.35), layout="constrained")
    for eje, escenario in zip(ejes, ("base", "textos_cortos")):
        for modelo, (etiqueta, color, marca) in SERIES.items():
            alfas = sorted({float(f["parametro"]) for f in ensayos if f["modelo"] == modelo})
            medias = [statistics.mean(
                max(columna(ensayos, "f1_validacion", modelo=modelo, escenario=escenario,
                            semilla=s, parametro=str(a))) for s in semillas) for a in alfas]
            eje.plot(alfas, medias, color=color, marker=marca, linewidth=1.8, markersize=6,
                     markeredgecolor="white", markeredgewidth=1.2, label=etiqueta, clip_on=False)
        eje.set_xscale("log", base=2)
        eje.set_xticks(alfas, [fraccion(a) for a in alfas])
        eje.yaxis.set_major_locator(MultipleLocator(0.05))
        eje.yaxis.set_major_formatter(lambda valor, _: f"{valor:.2f}".replace(".", ","))
        eje.minorticks_off()
        eje.set_title(f"Escenario: {ESCENARIOS[escenario].lower()}", fontsize=9, color=TEXTO, loc="left")
        eje.set_xlabel(r"Escala de ángulos $\alpha$", fontsize=8.5, color=TEXTO)
        estilo(eje)
    ejes[0].set_ylabel("F1 macro en validación", fontsize=8.5, color=TEXTO)
    ejes[0].annotate("valor del\navance 1", xy=(2, 0.938), xytext=(0.8, 0.875), fontsize=7.5,
                     color=TEXTO_SUAVE, ha="center",
                     arrowprops={"arrowstyle": "-", "color": TEXTO_SUAVE, "linewidth": 0.7})
    figura.legend(*ejes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
                  frameon=False, fontsize=8, labelcolor=TEXTO, handlelength=1.6, columnspacing=1.4)
    figura.savefig(destino / "sensibilidad_alfa.pdf")
    plt.close(figura)


def figura_matrices(carpeta, destino):
    """Matrices de kernel de entrenamiento, ordenadas por idioma."""
    datos = np.load(carpeta / "matrices_base_semilla_11.npz")
    azules = LinearSegmentedColormap.from_list("azules", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    paneles = [("cuantico_alfa_2", r"Kernel cuántico, $\alpha = 2$" + "\n(avance 1)"),
               ("cuantico_elegido", rf"Kernel cuántico, $\alpha$ = {fraccion(datos['alfa_elegido'])}"
                + "\n(elegido en validación)"),
               ("rbf", "Kernel RBF\n(elegido en validación)")]
    figura, ejes = plt.subplots(1, 3, figsize=(6.3, 2.45), layout="constrained")
    for eje, (clave, titulo) in zip(ejes, paneles):
        imagen = eje.imshow(datos[clave], vmin=0, vmax=1, cmap=azules, interpolation="nearest")
        mitad = datos[clave].shape[0] / 2
        eje.set_xticks([mitad / 2, 3 * mitad / 2], ["inglés", "español"])
        eje.set_yticks([mitad / 2, 3 * mitad / 2], ["inglés", "español"], rotation=90, va="center")
        eje.tick_params(length=0, labelsize=8, colors=TEXTO_SUAVE)
        eje.axhline(mitad - 0.5, color="white", linewidth=1.2)
        eje.axvline(mitad - 0.5, color="white", linewidth=1.2)
        for borde in eje.spines.values():
            borde.set_color(REJILLA)
        eje.set_title(titulo, fontsize=8.5, color=TEXTO)
    barra = figura.colorbar(imagen, ax=ejes, shrink=0.85, pad=0.02)
    barra.set_label("Similitud entre dos textos", fontsize=8, color=TEXTO)
    barra.ax.tick_params(labelsize=8, colors=TEXTO_SUAVE, length=0)
    barra.ax.yaxis.set_major_formatter(lambda valor, _: f"{valor:.1f}".replace(".", ","))
    barra.outline.set_visible(False)
    figura.savefig(destino / "kernels.pdf", dpi=300)
    plt.close(figura)


def principal():
    analizador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analizador.add_argument("--resultados", type=Path, default=RAIZ / "results" / "v1")
    analizador.add_argument("--destino", type=Path, default=RAIZ / "results" / "v1" / "informe")
    opciones = analizador.parse_args()
    carpeta = opciones.resultados.resolve()
    tablas, figuras = opciones.destino / "tables", opciones.destino / "figures"
    tablas.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)
    protocolo = cargar_protocolo()
    metricas, ensayos = leer_csv(carpeta / "metricas.csv"), leer_csv(carpeta / "ensayos.csv")
    diagnosticos = leer_csv(carpeta / "diagnosticos.csv")
    muestreo, ruido = leer_csv(carpeta / "muestreo.csv"), leer_csv(carpeta / "ruido.csv")

    recursos, _ = tabla_recursos(protocolo)
    contenidos = {
        "filas_f1": tabla_por_escenario(metricas, "f1_macro"),
        "filas_exactitud": tabla_por_escenario(metricas, "exactitud"),
        "filas_pareada": tabla_pareada(metricas),
        "filas_muestreo_ruido": tabla_muestreo_ruido(metricas, muestreo, ruido, protocolo),
        "filas_diagnosticos": tabla_diagnosticos(diagnosticos, ensayos),
        "filas_recursos": recursos,
    }
    for nombre, contenido in contenidos.items():
        (tablas / f"{nombre}.tex").write_text(contenido, encoding="utf-8")
        print(f"--- {nombre}\n{contenido}")
    figura_alfa(ensayos, figuras)
    figura_matrices(carpeta, figuras)
    print(f"Tablas y figuras en {opciones.destino}")


if __name__ == "__main__":
    principal()
