"""
renderizador.py
---------------
Dibuja un Modelo 3D sobre el video usando la pose (rvec, tvec) del marcador.

Pasos:
  1) Animación: rotar los vértices en Z (giro sobre el marcador) y elevarlos.
  2) cv2.projectPoints: proyecta cada vértice 3D a un píxel 2D usando
     la pose (rvec, tvec) y la matriz de cámara K  ->  p = K · [R|t] · P
  3) Algoritmo del pintor: se calcula la profundidad (Z en coordenadas de
     cámara) del centro de cada cara y se dibujan de la MÁS LEJANA a la
     MÁS CERCANA; así las caras cercanas tapan a las lejanas.
  4) Sombreado plano: cada cara se aclara/oscurece según el ángulo entre su
     normal y una luz fija, para que el sólido se perciba en 3D.
  5) cv2.fillConvexPoly rellena la cara y cv2.polylines dibuja su borde.
"""

import cv2
import numpy as np

# Dirección de la luz en coordenadas del marcador (desde arriba y al frente)
LUZ = np.array([0.3, -0.5, 0.8])
LUZ = LUZ / np.linalg.norm(LUZ)


def rotacion_z(grados):
    a = np.radians(grados)
    return np.array([[np.cos(a), -np.sin(a), 0.0],
                     [np.sin(a),  np.cos(a), 0.0],
                     [0.0, 0.0, 1.0]])


def sombrear(color, puntos_cara):
    """Iluminación plana: intensidad = ambiente + difusa·|normal · luz|."""
    normal = np.cross(puntos_cara[1] - puntos_cara[0], puntos_cara[2] - puntos_cara[0])
    largo = np.linalg.norm(normal)
    if largo < 1e-12:
        return color
    intensidad = 0.45 + 0.55 * abs(np.dot(normal / largo, LUZ))
    return tuple(int(min(255, canal * intensidad)) for canal in color)


def dibujar_modelo(frame, modelo, rvec, tvec, K, distorsion,
                   modo_malla=False, angulo=0.0, elevacion=0.0):
    """Proyecta y dibuja el modelo. Devuelve False si no se pudo dibujar."""
    # 1) Animación en el espacio del marcador
    vertices = modelo.vertices @ rotacion_z(angulo).T
    vertices[:, 2] += elevacion

    # Coordenadas de cámara (para la profundidad del pintor): Pc = R·P + t
    R, _ = cv2.Rodrigues(rvec)
    vertices_camara = vertices @ R.T + tvec.reshape(1, 3)
    if np.any(vertices_camara[:, 2] <= 1e-3):
        return False  # algún vértice queda detrás de la cámara

    # 2) Proyección 3D -> 2D
    puntos_2d, _ = cv2.projectPoints(vertices, rvec, tvec, K, distorsion)
    puntos_2d = puntos_2d.reshape(-1, 2)
    if np.abs(puntos_2d).max() > 1e5:
        return False
    puntos_2d = np.round(puntos_2d).astype(np.int32)

    # 3) Orden por profundidad: de la cara más lejana a la más cercana
    profundidades = [vertices_camara[list(c.indices), 2].mean() for c in modelo.caras]
    orden = np.argsort(profundidades)[::-1]

    for i in orden:
        cara = modelo.caras[i]
        indices = list(cara.indices)
        poligono = puntos_2d[indices]
        if modo_malla:
            # Wireframe: solo aristas, sin relleno
            cv2.polylines(frame, [poligono], True, cara.color, 1, cv2.LINE_AA)
        else:
            # 4) y 5) Relleno sombreado + borde oscuro definido
            color = sombrear(cara.color, vertices[indices])
            borde = tuple(int(c * 0.35) for c in color)
            cv2.fillConvexPoly(frame, poligono, color, cv2.LINE_AA)
            cv2.polylines(frame, [poligono], True, borde, 1, cv2.LINE_AA)
    return True
