"""
main.py - Ejercicio 2: Realidad Aumentada con marcadores ArUco
==============================================================
Une los módulos del proyecto:

    detector_aruco.py -> ArucoDetector.detectMarkers + cv2.solvePnP (pose)
    modelos_3d.py     -> vértices/caras de la Pirámide Maya, el cubo y el cristal
    renderizador.py   -> cv2.projectPoints + algoritmo del pintor + fillConvexPoly

Atajos:
    e : mostrar/ocultar ejes XYZ (el cubo, ID 1, siempre los muestra)
    m : alternar modo sólido / malla (wireframe)
    a : activar/pausar la animación (giro sobre el marcador)
    n : rotar la asignación de modelos entre IDs
    q : salir (también ESC)

Ejecutar desde la raíz del proyecto (primero imprime o muestra los marcadores):
    .venv\\Scripts\\python.exe EjercicioArUco\\generar_marcadores.py
    .venv\\Scripts\\python.exe EjercicioArUco\\main.py

Nota: NO se aplica efecto espejo; un marcador reflejado no es un ID válido.
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from detector_aruco import DetectorAruco, matriz_camara_aproximada
from modelos_3d import modelo_para_id
from renderizador import dibujar_modelo

VENTANA = "Ejercicio 2 - Realidad Aumentada ArUco"
LARGO_EJES = 0.7        # en unidades del marcador
AMPLITUD_FLOTE = 0.06   # cuánto sube/baja el cristal

AMARILLO, BLANCO, VERDE, GRIS = (0, 255, 255), (255, 255, 255), (0, 255, 0), (150, 150, 150)


@dataclass
class Estado:
    """Opciones controladas por teclado y ángulo acumulado de cada marcador."""
    mostrar_ejes: bool = False
    modo_malla: bool = False
    animar: bool = True
    desplazamiento: int = 0
    angulos: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Dibujo de textos y menú (cv2.putText solo admite ASCII)
# ----------------------------------------------------------------------------
def texto(img, cadena, pos, escala=0.5, color=BLANCO, grosor=1):
    cv2.putText(img, cadena, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(img, cadena, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def dibujar_menu(frame, estado, n_marcadores, fps):
    si_no = lambda v: "ON" if v else "OFF"
    lineas = [
        f"e: ejes XYZ [{si_no(estado.mostrar_ejes)}]",
        f"m: modo [{'MALLA' if estado.modo_malla else 'SOLIDO'}]",
        f"a: animacion [{si_no(estado.animar)}]",
        "n: cambiar modelos",
        "q: salir",
    ]
    capa = frame.copy()
    cv2.rectangle(capa, (5, 5), (225, 32 + 20 * len(lineas)), (40, 40, 40), -1)
    cv2.addWeighted(capa, 0.6, frame, 0.4, 0, frame)
    texto(frame, "MENU", (12, 24), 0.55, AMARILLO)
    for i, linea in enumerate(lineas):
        texto(frame, linea, (12, 46 + 20 * i))
    texto(frame, f"Marcadores: {n_marcadores}   FPS: {fps:.0f}", (10, frame.shape[0] - 12), 0.5, VERDE)


# ----------------------------------------------------------------------------
# Procesamiento de un frame: detectar -> pose -> modelo 3D
# ----------------------------------------------------------------------------
def procesar_frame(frame, detector, K, distorsion, estado, dt):
    """Detecta todos los marcadores del frame y dibuja su modelo. Devuelve cuántos hay."""
    # 1) Detección: esquinas 2D + IDs de todos los marcadores visibles
    esquinas, ids = detector.detectar(frame)
    if ids is None:
        return 0
    cv2.aruco.drawDetectedMarkers(frame, esquinas, ids)  # contorno verde + ID

    # 2) Pose de cada marcador con solvePnP
    detecciones = []
    for esq, id_marcador in zip(esquinas, ids.flatten()):
        rvec, tvec = detector.estimar_pose(esq, K, distorsion)
        if rvec is not None:
            detecciones.append((float(tvec[2, 0]), int(id_marcador), esq, rvec, tvec))

    # Marcadores lejanos primero: los modelos cercanos quedan por encima
    detecciones.sort(key=lambda d: d[0], reverse=True)

    # 3) Modelo 3D anclado a cada marcador
    for distancia, id_marcador, esq, rvec, tvec in detecciones:
        modelo = modelo_para_id(id_marcador, estado.desplazamiento)

        # Animación: el ángulo avanza solo si está activa (tecla 'a')
        angulo = estado.angulos.get(id_marcador, 0.0)
        if estado.animar:
            angulo = (angulo + modelo.velocidad_giro * dt) % 360.0
            estado.angulos[id_marcador] = angulo
        elevacion = AMPLITUD_FLOTE * (1 + np.sin(np.radians(3 * angulo))) if modelo.flota else 0.0

        dibujar_modelo(frame, modelo, rvec, tvec, K, distorsion,
                       estado.modo_malla, angulo, elevacion)

        # Ejes XYZ: X rojo, Y verde, Z azul (Z sale del marcador)
        if estado.mostrar_ejes or modelo.ejes:
            cv2.drawFrameAxes(frame, K, distorsion, rvec, tvec, LARGO_EJES, 2)

        x, y = esq.reshape(4, 2)[0].astype(int)
        texto(frame, f"ID {id_marcador}: {modelo.nombre}", (x, max(y - 10, 15)), 0.5, AMARILLO)
        texto(frame, f"dist={distancia:.1f} (lados)", (x, max(y + 8, 30)), 0.4, GRIS)

    return len(detecciones)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: no se pudo abrir la camara (prueba cambiar el indice 0 por 1).")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = DetectorAruco(cv2.aruco.DICT_4X4_50, lado_marcador=1.0)
    estado = Estado()
    K = distorsion = None
    t_anterior, fps = time.time(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Error: no se pudo leer un frame de la camara.")
            break
        if K is None:  # la matriz de cámara depende de la resolución real
            K, distorsion = matriz_camara_aproximada(frame.shape[1], frame.shape[0])

        ahora = time.time()
        dt, t_anterior = ahora - t_anterior, ahora
        fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)

        n = procesar_frame(frame, detector, K, distorsion, estado, dt)
        dibujar_menu(frame, estado, n, fps)
        cv2.imshow(VENTANA, frame)

        tecla = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
            break
        if tecla in (ord("q"), 27):
            break
        elif tecla == ord("e"):
            estado.mostrar_ejes = not estado.mostrar_ejes
        elif tecla == ord("m"):
            estado.modo_malla = not estado.modo_malla
        elif tecla == ord("a"):
            estado.animar = not estado.animar
        elif tecla == ord("n"):
            estado.desplazamiento += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
