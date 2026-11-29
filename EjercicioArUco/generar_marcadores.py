"""
generar_marcadores.py
---------------------
Genera los marcadores ArUco (diccionario DICT_4X4_50, IDs 0, 1 y 2) como PNG
listos para imprimir o mostrar en el celular.

Cada marcador lleva un margen blanco amplio ("zona de silencio"): el detector
necesita ver el cuadro negro del marcador rodeado de blanco para encontrarlo.

Ejecutar desde la raíz del proyecto:
    .venv\\Scripts\\python.exe EjercicioArUco\\generar_marcadores.py
"""

import os

import cv2
import numpy as np

DIR_MARCADORES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "marcadores")
DICCIONARIO = cv2.aruco.DICT_4X4_50
IDS = (0, 1, 2)
LADO_PX = 400      # tamaño del marcador en píxeles
MARGEN_PX = 120    # borde blanco alrededor (~2 módulos del marcador)
DESCRIPCION = {0: "Piramide Maya", 1: "Cubo + ejes XYZ", 2: "Cristal animado"}


def generar_marcador(diccionario, id_marcador):
    """Crea la imagen del marcador con margen blanco y una etiqueta de texto."""
    # generateImageMarker dibuja el patrón binario del ID (borderBits=1: borde negro)
    marcador = cv2.aruco.generateImageMarker(diccionario, id_marcador, LADO_PX)
    # Margen blanco alrededor del marcador
    imagen = cv2.copyMakeBorder(marcador, MARGEN_PX, MARGEN_PX, MARGEN_PX, MARGEN_PX,
                                cv2.BORDER_CONSTANT, value=255)
    etiqueta = f"ID {id_marcador} - DICT_4X4_50 - {DESCRIPCION.get(id_marcador, '')}"
    cv2.putText(imagen, etiqueta, (20, imagen.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    return imagen


def guardar_png(ruta, imagen):
    """imencode + tofile funciona aunque la ruta tenga acentos o espacios (Windows)."""
    ok, buffer = cv2.imencode(".png", imagen)
    if ok:
        buffer.tofile(ruta)
    return ok


def main():
    os.makedirs(DIR_MARCADORES, exist_ok=True)
    diccionario = cv2.aruco.getPredefinedDictionary(DICCIONARIO)

    imagenes = []
    for id_marcador in IDS:
        imagen = generar_marcador(diccionario, id_marcador)
        ruta = os.path.join(DIR_MARCADORES, f"marcador_{id_marcador}.png")
        guardar_png(ruta, imagen)
        imagenes.append(imagen)
        print(f"Guardado: {ruta}")

    # Hoja con los tres marcadores juntos (cómoda para imprimir en una sola página)
    hoja = np.hstack(imagenes)
    ruta_hoja = os.path.join(DIR_MARCADORES, "hoja_marcadores.png")
    guardar_png(ruta_hoja, hoja)
    print(f"Guardado: {ruta_hoja}")


if __name__ == "__main__":
    main()
