"""
main.py - Ejercicio 1: Reconocimiento de letras del lenguaje de señas
=====================================================================
Punto de entrada. Une los módulos del proyecto:

    segmentacion.py    -> máscara de piel (YCrCb + morfología + trackbars)
    caracteristicas.py -> findContours, convexHull, convexityDefects, métricas
    clasificador.py    -> k-NN con NumPy
    almacenamiento.py  -> lectura/escritura de datos/muestras.json

Atajos de teclado (ventana principal):
    t : entrenar una letra (luego pulsar la letra)
    c : borrar las muestras de una letra (luego pulsar la letra)
    r : restablecer los umbrales de piel
    q : salir           ESC : cancelar la acción actual

Ejecutar desde la raíz del proyecto:
    .venv\\Scripts\\python.exe EjercicioManos\\main.py
"""

import time
from collections import Counter, deque

import cv2

from almacenamiento import (RUTA_MUESTRAS, cargar_muestras, eliminar_letra,
                            guardar_muestras, resumen_por_letra)
from caracteristicas import analizar_mano
from clasificador import ClasificadorKNN
from segmentacion import (VENTANA_MASCARA, crear_trackbars, leer_rango_piel,
                        restablecer_trackbars, segmentar_piel)

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
VENTANA_PRINCIPAL = "Ejercicio 1 - Lenguaje de señas"
MUESTRAS_POR_LETRA = 40     # frames guardados en cada entrenamiento
FRAMES_ENTRE_MUESTRAS = 2   # guarda 1 de cada 2 frames -> más variación
SEGUNDOS_PREPARACION = 3    # cuenta regresiva antes de capturar
TAM_HISTORIAL = 10          # frames usados para estabilizar la predicción
TECLA_ESC = 27

# Estados de la aplicación (máquina de estados simple)
RECONOCER = "reconocer"
PEDIR_LETRA = "pedir_letra"
PREPARANDO = "preparando"
CAPTURANDO = "capturando"
PEDIR_BORRAR = "pedir_borrar"

# Colores BGR
VERDE, ROJO, AZUL = (0, 255, 0), (0, 0, 255), (255, 0, 0)
AMARILLO, GRIS, BLANCO, CIAN = (0, 255, 255), (150, 150, 150), (255, 255, 255), (255, 255, 0)


# ----------------------------------------------------------------------------
# Utilidades de dibujo (cv2.putText solo admite ASCII: textos sin acentos)
# ----------------------------------------------------------------------------
def texto(img, cadena, pos, escala=0.6, color=BLANCO, grosor=1):
    """Texto con borde negro para que se lea sobre cualquier fondo."""
    cv2.putText(img, cadena, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(img, cadena, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def calcular_roi(ancho, alto):
    """Recuadro fijo (cuadrado) en el lado derecho de la imagen."""
    lado = int(min(ancho, alto) * 0.6)
    x2 = ancho - 30
    y1 = 70
    return x2 - lado, y1, x2, y1 + lado


def dibujar_analisis(roi, mano):
    """Dibuja contorno, convex hull, rectángulo y defectos de convexidad sobre la ROI."""
    cv2.drawContours(roi, [mano["contorno"]], -1, AZUL, 2)   # contorno (azul)
    cv2.drawContours(roi, [mano["hull"]], -1, ROJO, 2)       # convex hull (rojo)
    x, y, w, h = mano["rectangulo"]
    cv2.rectangle(roi, (x, y), (x + w, y + h), CIAN, 1)      # caja envolvente

    for d in mano["defectos"]:
        # Amarillo = hueco entre dedos (ángulo agudo); gris = valle abierto
        color = AMARILLO if d["es_dedo"] else GRIS
        cv2.line(roi, d["inicio"], d["valle"], color, 1)
        cv2.line(roi, d["valle"], d["fin"], color, 1)
        cv2.circle(roi, d["valle"], 6, color, -1)
        cv2.circle(roi, d["inicio"], 4, VERDE, -1)
        cv2.circle(roi, d["fin"], 4, VERDE, -1)


def dibujar_menu(frame, resumen):
    """Menú semitransparente con los atajos y las letras entrenadas."""
    lineas = ["t: entrenar letra", "c: borrar letra", "r: reset piel",
            "q: salir  | ESC: cancelar"]
    entrenadas = " ".join(f"{l}({n})" for l, n in resumen.items()) or "ninguna"

    capa = frame.copy()
    cv2.rectangle(capa, (5, 5), (265, 30 + 22 * (len(lineas) + 1)), (40, 40, 40), -1)
    cv2.addWeighted(capa, 0.6, frame, 0.4, 0, frame)
    texto(frame, "MENU", (12, 25), 0.55, AMARILLO)
    for i, linea in enumerate(lineas):
        texto(frame, linea, (12, 48 + 22 * i), 0.5)
    texto(frame, "Letras: " + entrenadas, (10, frame.shape[0] - 12), 0.5, CIAN)


def dibujar_progreso(frame, actual, total, x, y, ancho):
    cv2.rectangle(frame, (x, y), (x + ancho, y + 18), BLANCO, 1)
    cv2.rectangle(frame, (x, y), (x + int(ancho * actual / total), y + 18), VERDE, -1)
    texto(frame, f"{actual}/{total}", (x + ancho + 8, y + 15), 0.5)


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: no se pudo abrir la camara (prueba cambiar el indice 0 por 1).")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cv2.namedWindow(VENTANA_PRINCIPAL)
    crear_trackbars(VENTANA_MASCARA)

    # Carga de datos persistentes y entrenamiento inicial del k-NN
    muestras = cargar_muestras()
    clasificador = ClasificadorKNN(k=5)
    clasificador.entrenar(muestras)
    print(f"Muestras cargadas: {len(muestras)} -> {resumen_por_letra(muestras)}")

    estado = RECONOCER
    letra_actual = None
    capturadas = []           # muestras de la sesión de entrenamiento en curso
    t_inicio = 0.0
    contador_frames = 0
    historial = deque(maxlen=TAM_HISTORIAL)
    mensaje, t_mensaje = "", 0.0

    def avisar(cadena):
        nonlocal mensaje, t_mensaje
        mensaje, t_mensaje = cadena, time.time()
        print(cadena)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Error: no se pudo leer un frame de la camara.")
            break

        # 1) Efecto espejo y recuadro (ROI) donde se coloca la mano
        frame = cv2.flip(frame, 1)
        x1, y1, x2, y2 = calcular_roi(frame.shape[1], frame.shape[0])
        roi = frame[y1:y2, x1:x2]   # vista: dibujar en roi dibuja en frame

        # 2) Segmentación de piel y 3) extracción de características
        inferior, superior = leer_rango_piel()
        mascara = segmentar_piel(roi, inferior, superior)
        mano = analizar_mano(mascara)
        if mano is not None:
            dibujar_analisis(roi, mano)
        cv2.rectangle(frame, (x1, y1), (x2, y2), VERDE, 2)

        # 4) Lógica según el estado actual
        if estado == RECONOCER:
            if mano is None:
                historial.clear()
                texto(frame, "Coloca la mano en el recuadro", (x1, y1 - 12), 0.55)
            elif not clasificador.entrenado:
                texto(frame, "Sin datos: pulsa 't' para entrenar", (x1 - 60, y1 - 12), 0.55, AMARILLO)
            else:
                letra, confianza, distancia = clasificador.predecir(mano["vector"])
                historial.append(letra)
                # Letra estable = la más frecuente en los últimos frames
                estable = Counter(historial).most_common(1)[0][0]
                color = VERDE if estable != "?" else ROJO
                texto(frame, f"Letra: {estable}", (x1, y1 - 30), 1.0, color, 2)
                texto(frame, f"conf {confianza * 100:.0f}%  dist {distancia:.2f}  huecos {mano['huecos_dedos']}",
                    (x1, y1 - 8), 0.5)

        elif estado == PEDIR_LETRA:
            texto(frame, "Pulsa la LETRA a entrenar (ESC cancela)", (20, 200), 0.7, AMARILLO, 2)

        elif estado == PEDIR_BORRAR:
            texto(frame, "Pulsa la LETRA a borrar (ESC cancela)", (20, 200), 0.7, ROJO, 2)

        elif estado == PREPARANDO:
            restante = SEGUNDOS_PREPARACION - (time.time() - t_inicio)
            texto(frame, f"Letra '{letra_actual}': preparate... {max(restante, 0):.0f}",
                (20, 200), 0.8, AMARILLO, 2)
            if restante <= 0:
                estado, capturadas, contador_frames = CAPTURANDO, [], 0

        elif estado == CAPTURANDO:
            contador_frames += 1
            # Se guarda una muestra cada N frames, solo si hay mano detectada
            if mano is not None and contador_frames % FRAMES_ENTRE_MUESTRAS == 0:
                capturadas.append((letra_actual, mano["vector"].tolist()))
            texto(frame, f"Capturando '{letra_actual}' - varia angulo y distancia",
                (20, y2 + 30), 0.6, VERDE, 2)
            dibujar_progreso(frame, len(capturadas), MUESTRAS_POR_LETRA, 20, y2 + 45, 300)

            if len(capturadas) >= MUESTRAS_POR_LETRA:
                # 5) Guardar en JSON y re-entrenar al instante
                muestras.extend(capturadas)
                guardar_muestras(muestras)
                clasificador.entrenar(muestras)
                historial.clear()
                estado = RECONOCER
                avisar(f"Letra '{letra_actual}' guardada en {RUTA_MUESTRAS}")

        # Mensajes temporales, menú y ventanas
        if mensaje and time.time() - t_mensaje < 3:
            texto(frame, mensaje[:70], (10, frame.shape[0] - 40), 0.5, VERDE)
        dibujar_menu(frame, resumen_por_letra(muestras))
        cv2.imshow(VENTANA_PRINCIPAL, frame)
        cv2.imshow(VENTANA_MASCARA, mascara)

        # 6) Teclado
        tecla = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(VENTANA_PRINCIPAL, cv2.WND_PROP_VISIBLE) < 1:
            break  # se cerró la ventana con la X
        if tecla == 255:
            continue  # ninguna tecla
        caracter = chr(tecla).upper() if tecla < 128 and chr(tecla).isalpha() else None

        if estado == RECONOCER:
            if tecla in (ord("q"), TECLA_ESC):
                break
            elif tecla == ord("t"):
                estado = PEDIR_LETRA
            elif tecla == ord("c"):
                estado = PEDIR_BORRAR
            elif tecla == ord("r"):
                restablecer_trackbars()
                avisar("Umbrales de piel restablecidos")

        elif estado in (PEDIR_LETRA, PEDIR_BORRAR):
            if tecla == TECLA_ESC:
                estado = RECONOCER
                avisar("Accion cancelada")
            elif caracter:
                if estado == PEDIR_LETRA:
                    letra_actual, t_inicio, estado = caracter, time.time(), PREPARANDO
                else:
                    muestras, eliminadas = eliminar_letra(muestras, caracter)
                    guardar_muestras(muestras)
                    clasificador.entrenar(muestras)
                    historial.clear()
                    estado = RECONOCER
                    avisar(f"Letra '{caracter}': {eliminadas} muestras eliminadas")

        elif estado in (PREPARANDO, CAPTURANDO) and tecla == TECLA_ESC:
            estado = RECONOCER
            avisar("Entrenamiento cancelado (no se guardo nada)")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
