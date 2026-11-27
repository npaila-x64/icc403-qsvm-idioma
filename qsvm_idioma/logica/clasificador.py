"""SVM con kernel precomputado: kernel RBF, selección y evaluación.

El SVM RBF y el QSVM usan estas mismas funciones. Solo cambia la matriz de
similitudes que reciben.
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

from qsvm_idioma import IDIOMAS


def gamma_de_referencia(X):
    """Heurística ``scale`` de scikit-learn: 1 / (n.º de variables · varianza)."""
    return 1.0 / (X.shape[1] * X.var())


def kernel_rbf(A, B, gamma):
    return rbf_kernel(A, B, gamma=gamma)


def metricas(reales, predichos):
    return {"exactitud": float(accuracy_score(reales, predichos)),
            "f1_macro": float(f1_score(reales, predichos, average="macro",
                                       labels=IDIOMAS, zero_division=0))}


def seleccionar(candidatos, y_ent, y_val, valores_c):
    """Prueba cada kernel candidato con cada C y elige por F1 macro en validación.

    ``candidatos`` es una lista de (parámetro del kernel, K_ent, K_val), en
    orden creciente del parámetro. Ante empate gana el menor C y, después, el
    menor parámetro del kernel.
    """
    ensayos = []
    for parametro, k_ent, k_val in candidatos:
        for c in valores_c:
            modelo = SVC(C=c, kernel="precomputed").fit(k_ent, y_ent)
            f1 = metricas(y_val, modelo.predict(k_val))["f1_macro"]
            ensayos.append({"parametro": parametro, "C": c, "f1_validacion": f1})
    elegido = min(ensayos, key=lambda e: (-e["f1_validacion"], e["C"], e["parametro"]))
    return elegido, ensayos


def evaluar(k_ent, y_ent, k_pru, y_pru, c):
    """Ajusta con entrenamiento y mide una sola vez en prueba."""
    modelo = SVC(C=c, kernel="precomputed").fit(k_ent, y_ent)
    predichos = modelo.predict(k_pru)
    return metricas(y_pru, predichos), predichos


def diagnostico(k_ent, y_ent):
    """Resume cuánto se parecen entre sí los textos de entrenamiento según el kernel."""
    distintos = ~np.eye(len(y_ent), dtype=bool)
    mismo_idioma = y_ent[:, None] == y_ent[None, :]
    return {"mediana_similitud": float(np.median(k_ent[distintos])),
            "similitud_mismo_idioma": float(k_ent[distintos & mismo_idioma].mean()),
            "similitud_entre_idiomas": float(k_ent[~mismo_idioma].mean())}
