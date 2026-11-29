"""
detector_aruco.py
-----------------
Detección de marcadores ArUco (API moderna de OpenCV 5.x) y estimación de pose.

1) Detección:
       getPredefinedDictionary -> qué patrones existen (DICT_4X4_50: 50 IDs de 4x4 bits)
       DetectorParameters      -> ajustes del detector (umbrales, refinamiento)
       ArucoDetector.detectMarkers(gris) -> esquinas (4 puntos 2D) + IDs

2) Pose con cv2.solvePnP (reemplaza a estimatePoseSingleMarkers, obsoleto):
       Conocemos 4 puntos 3D del marcador (sus esquinas en el plano Z = 0) y
       sus 4 proyecciones 2D en la imagen. solvePnP calcula la rotación (rvec)
       y traslación (tvec) que llevan el marcador al sistema de la cámara.

Sistema de coordenadas del marcador (unidades = lado del marcador):
       X a la derecha, Y hacia arriba, Z saliendo del marcador hacia la cámara.
"""

import cv2
import numpy as np


def matriz_camara_aproximada(ancho, alto):
    """
    Matriz intrínseca K sin calibrar:
        [fx  0 cx]
        [ 0 fy cy]     fx = fy ≈ ancho (campo de visión horizontal ~53°,
        [ 0  0  1]     típico de una webcam); centro óptico = centro de imagen.
    Se asume que la lente no tiene distorsión (coeficientes en cero).
    """
    f = float(ancho)
    K = np.array([[f, 0.0, ancho / 2.0],
                  [0.0, f, alto / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    distorsion = np.zeros((5, 1), dtype=np.float64)
    return K, distorsion


class DetectorAruco:
    def __init__(self, id_diccionario=cv2.aruco.DICT_4X4_50, lado_marcador=1.0):
        self.diccionario = cv2.aruco.getPredefinedDictionary(id_diccionario)
        self.parametros = cv2.aruco.DetectorParameters()
        # Refinamiento subpíxel de esquinas: pose más estable (menos temblor)
        self.parametros.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.diccionario, self.parametros)

        # Esquinas 3D del marcador en el MISMO orden que entrega detectMarkers:
        # superior-izq, superior-der, inferior-der, inferior-izq (horario).
        m = lado_marcador / 2.0
        self.puntos_3d = np.array([[-m,  m, 0.0],
                                   [ m,  m, 0.0],
                                   [ m, -m, 0.0],
                                   [-m, -m, 0.0]], dtype=np.float32)

    def detectar(self, frame_bgr):
        """Devuelve (esquinas, ids). ids es None si no se encontró ningún marcador."""
        gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        esquinas, ids, _rechazados = self.detector.detectMarkers(gris)
        return esquinas, ids

    def estimar_pose(self, esquinas_marcador, K, distorsion):
        """
        solvePnP con SOLVEPNP_IPPE_SQUARE: método especializado para 4 puntos
        coplanares que forman un cuadrado (justo el caso de un marcador).
        Devuelve (rvec, tvec) o (None, None) si falla.
        """
        puntos_2d = esquinas_marcador.reshape(4, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(self.puntos_3d, puntos_2d, K, distorsion,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        return (rvec, tvec) if ok else (None, None)
