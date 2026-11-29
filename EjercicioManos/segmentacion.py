"""
segmentacion.py
---------------
Segmentación de la mano por color de piel en el espacio YCrCb.

¿Por qué YCrCb?
    - Y  = luminancia (brillo).
    - Cr = diferencia al rojo, Cb = diferencia al azul (crominancia).
    El tono de la piel humana se concentra en un rango estrecho de Cr/Cb
    casi independiente del brillo, así que ignorando (o relajando) Y la
    segmentación es más robusta a cambios de iluminación que en BGR.

La ventana de la máscara incluye trackbars para ajustar los rangos en vivo.
"""

import cv2
import numpy as np

VENTANA_MASCARA = "Mascara de piel"

# Rangos clásicos de piel en YCrCb (Chai & Ngan). Ajustables con trackbars.
RANGO_POR_DEFECTO = {
    "Y min": 0,
    "Y max": 255,
    "Cr min": 133,
    "Cr max": 173,
    "Cb min": 77,
    "Cb max": 127,
}


def crear_trackbars(ventana=VENTANA_MASCARA):
    """Crea la ventana de la máscara con un trackbar por cada límite YCrCb."""
    cv2.namedWindow(ventana)
    for nombre, valor in RANGO_POR_DEFECTO.items():
        cv2.createTrackbar(nombre, ventana, valor, 255, lambda _v: None)


def restablecer_trackbars(ventana=VENTANA_MASCARA):
    """Devuelve todos los trackbars a sus valores por defecto (tecla 'r')."""
    for nombre, valor in RANGO_POR_DEFECTO.items():
        cv2.setTrackbarPos(nombre, ventana, valor)


def leer_rango_piel(ventana=VENTANA_MASCARA):
    """Lee los trackbars y devuelve los límites (inferior, superior) en YCrCb."""
    v = {nombre: cv2.getTrackbarPos(nombre, ventana) for nombre in RANGO_POR_DEFECTO}
    inferior = np.array([v["Y min"], v["Cr min"], v["Cb min"]], dtype=np.uint8)
    superior = np.array([v["Y max"], v["Cr max"], v["Cb max"]], dtype=np.uint8)
    return inferior, superior


def segmentar_piel(roi_bgr, inferior, superior):
    """
    Convierte la ROI a YCrCb, umbraliza por color de piel y limpia la
    máscara con operaciones morfológicas. Devuelve una imagen binaria (0/255).
    """
    # 1) Suavizado previo para reducir el ruido del sensor
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb = cv2.GaussianBlur(ycrcb, (5, 5), 0)

    # 2) Umbral por rango de color: píxel = 255 si está dentro del rango de piel
    mascara = cv2.inRange(ycrcb, inferior, superior)

    # 3) Limpieza morfológica con un kernel elíptico
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    # Apertura (erosión + dilatación): elimina puntos sueltos de "falsa piel"
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel, iterations=1)
    # Cierre (dilatación + erosión): rellena huecos pequeños dentro de la mano
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Filtro de mediana: suaviza el borde para obtener un contorno más limpio
    mascara = cv2.medianBlur(mascara, 5)
    return mascara
