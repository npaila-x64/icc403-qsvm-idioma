"""Convierte cada texto en unas pocas variables numéricas (ángulos)."""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler


class Representacion:
    """TF-IDF de n-gramas de caracteres, reducción SVD y escala a [0, π].

    Todo se ajusta solo con los textos de entrenamiento.
    """

    def __init__(self, variables, protocolo):
        opciones = protocolo["representacion"]
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=tuple(opciones["ngramas"]),
                                     lowercase=True, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=variables, random_state=opciones["semilla_svd"])
        self.escala = MinMaxScaler(feature_range=tuple(opciones["rango_angulos"]), clip=True)
        self.textos_sin_ngramas = {}

    def ajustar(self, textos):
        """Aprende vocabulario, proyección y escala; devuelve los ángulos."""
        frecuencias = self.tfidf.fit_transform(textos)
        return self.escala.fit_transform(self.svd.fit_transform(frecuencias))

    def transformar(self, textos, nombre):
        """Aplica lo aprendido a textos nuevos y cuenta los que quedan vacíos."""
        frecuencias = self.tfidf.transform(textos)
        self.textos_sin_ngramas[nombre] = int(np.sum(frecuencias.getnnz(axis=1) == 0))
        return self.escala.transform(self.svd.transform(frecuencias))
