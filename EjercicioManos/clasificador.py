"""
clasificador.py
---------------
Clasificador k-NN (k vecinos más cercanos) implementado solo con NumPy.

Idea: para un vector nuevo se mide la distancia euclidiana a TODAS las
muestras guardadas, se toman las k más cercanas y gana la letra más votada.

Detalles importantes:
  * Normalización z-score: cada característica se centra (media 0) y se
    escala (desviación 1). Sin esto, una característica con valores grandes
    (p. ej. hu7 ~ 10) dominaría frente a otra pequeña (solidez ~ 0.9).
  * Pesos: se da más importancia a las características más discriminantes
    (huecos entre dedos, solidez, aspecto) y menos a los momentos de Hu.
  * Rechazo: si incluso los vecinos ganadores están lejos, se responde "?".
"""

import numpy as np

from caracteristicas import NOMBRES_CARACTERISTICAS

# Peso de cada característica en la distancia (mismo orden que NOMBRES_CARACTERISTICAS)
PESOS_POR_NOMBRE = {
    "huecos_dedos": 2.0,
    "defectos_profundos": 1.0,
    "relacion_aspecto": 1.5,
    "extension": 1.0,
    "solidez": 1.5,
    "circularidad": 1.0,
    "profundidad_max": 1.0,
    "angulo_principal": 1.0,
}
PESOS = np.array([PESOS_POR_NOMBRE.get(n, 0.4) for n in NOMBRES_CARACTERISTICAS])


class ClasificadorKNN:
    def __init__(self, k=5, umbral_distancia=4.0):
        self.k = k
        self.umbral_distancia = umbral_distancia  # mayor -> más permisivo
        self.X = None          # muestras normalizadas (N x D)
        self.y = None          # etiquetas (N,)
        self.media = None
        self.desviacion = None

    @property
    def entrenado(self):
        return self.X is not None and len(self.X) > 0

    def entrenar(self, muestras):
        """Recibe [(etiqueta, vector), ...]. k-NN no "aprende": solo memoriza."""
        if not muestras:
            self.X = self.y = None
            return
        etiquetas, vectores = zip(*muestras)
        X = np.asarray(vectores, dtype=np.float64)
        self.media = X.mean(axis=0)
        self.desviacion = X.std(axis=0)
        self.desviacion[self.desviacion < 1e-6] = 1.0  # evita dividir entre 0
        self.X = self._normalizar(X)
        self.y = np.asarray(etiquetas)

    def _normalizar(self, X):
        return (X - self.media) / self.desviacion * PESOS

    def predecir(self, vector):
        """
        Devuelve (letra, confianza, distancia_media):
          confianza = votos de la letra ganadora / k
          distancia = distancia media a los vecinos de esa letra
        """
        if not self.entrenado:
            return None, 0.0, float("inf")

        v = self._normalizar(np.asarray(vector, dtype=np.float64))
        distancias = np.linalg.norm(self.X - v, axis=1)

        k = min(self.k, len(distancias))
        vecinos = np.argsort(distancias)[:k]

        # Votación: más votos gana; en empate, menor distancia media
        mejor = None
        for letra in np.unique(self.y[vecinos]):
            d_letra = distancias[vecinos][self.y[vecinos] == letra]
            clave = (len(d_letra), -d_letra.mean())
            if mejor is None or clave > mejor[0]:
                mejor = (clave, letra, d_letra.mean())

        (votos, _), letra, dist_media = mejor
        confianza = votos / k
        if dist_media > self.umbral_distancia:
            return "?", confianza, dist_media  # gesto desconocido
        return str(letra), confianza, dist_media
