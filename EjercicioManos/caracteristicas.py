"""
caracteristicas.py
------------------
Extracción de características geométricas de la mano a partir de la máscara.

Flujo:
    máscara binaria
      -> cv2.findContours      : contorno (silueta) de la mano
      -> cv2.convexHull        : envolvente convexa ("liga" alrededor de la mano)
      -> cv2.convexityDefects  : valles entre el contorno y el hull (huecos entre dedos)
      -> métricas de forma     : aspecto, extensión, solidez, circularidad, Hu
      -> vector numérico       : lo que usa el clasificador k-NN

Criterios para diferenciar los gestos (ejemplos):
    A (puño, pulgar al costado): 0 huecos, solidez alta (~0.9), forma compacta.
    L (pulgar + índice)        : 1 valle profundo y ABIERTO (ángulo ~90°),
                                 solidez baja, caja más ancha.
    V (índice + medio)         : 1 hueco estrecho (ángulo agudo), mano alta y delgada.
    W (3 dedos)                : 2 huecos estrechos, solidez aún menor.
"""

import math

import cv2
import numpy as np

# Área mínima (px) para considerar que el contorno es una mano y no ruido
AREA_MINIMA = 3000
# Un defecto cuenta solo si su profundidad supera este % del tamaño de la mano
PROFUNDIDAD_MIN_REL = 0.10
# Un valle con ángulo menor a este valor se considera un hueco ENTRE DEDOS
ANGULO_MAX_DEDOS = 90.0

# Orden fijo de las características (se guarda en el JSON para validar datos)
NOMBRES_CARACTERISTICAS = [
    "huecos_dedos",       # nº de valles estrechos (ángulo < 90°) -> dedos separados
    "defectos_profundos", # nº total de valles profundos (cualquier ángulo)
    "relacion_aspecto",   # ancho / alto del rectángulo envolvente
    "extension",          # área contorno / área rectángulo envolvente
    "solidez",            # área contorno / área convex hull
    "circularidad",       # 4·pi·área / perímetro²
    "profundidad_max",    # valle más profundo / tamaño de la mano
    "angulo_principal",   # ángulo del valle más profundo / 180
    "hu1", "hu2", "hu3", "hu4", "hu5", "hu6", "hu7",  # momentos de Hu (log)
]


def _distancia(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _angulo_en_valle(inicio, fin, valle):
    """Ángulo (grados) en el punto del valle usando la ley de cosenos."""
    a = _distancia(inicio, fin)
    b = _distancia(inicio, valle)
    c = _distancia(fin, valle)
    if b == 0 or c == 0:
        return 180.0
    coseno = (b * b + c * c - a * a) / (2 * b * c)
    return math.degrees(math.acos(max(-1.0, min(1.0, coseno))))


def obtener_contorno_mano(mascara):
    """
    cv2.findContours busca los bordes de las regiones blancas de la máscara.
      - RETR_EXTERNAL       : solo contornos exteriores (ignora huecos internos).
      - CHAIN_APPROX_SIMPLE : comprime segmentos rectos (menos puntos).
    Se toma el contorno de MAYOR área, que asumimos es la mano.
    """
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    contorno = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(contorno) < AREA_MINIMA:
        return None
    # Simplificación ligera: quita "dientes" del borde que generan defectos falsos
    epsilon = 0.003 * cv2.arcLength(contorno, True)
    return cv2.approxPolyDP(contorno, epsilon, True)


def obtener_defectos(contorno, tamano_mano):
    """
    cv2.convexHull(returnPoints=False) devuelve ÍNDICES del contorno que forman
    la envolvente; cv2.convexityDefects los necesita así. Cada defecto es
    (inicio, fin, punto_mas_lejano, profundidad*256). Se filtran por profundidad
    y se clasifican como "hueco entre dedos" según el ángulo del valle.
    """
    indices_hull = cv2.convexHull(contorno, returnPoints=False)
    if indices_hull is None or len(indices_hull) < 4:
        return []
    try:
        defectos = cv2.convexityDefects(contorno, indices_hull)
    except cv2.error:
        # Ocurre con contornos que se auto-intersectan; se ignora ese frame
        return []
    if defectos is None:
        return []

    resultado = []
    # reshape(-1, 4): cada fila = (inicio, fin, valle, profundidad)
    for s, e, f, d in defectos.reshape(-1, 4):
        profundidad = d / 256.0  # OpenCV la guarda en punto fijo (x256)
        if profundidad < PROFUNDIDAD_MIN_REL * tamano_mano:
            continue  # valle poco profundo: ruido del borde, no es un dedo
        inicio = tuple(int(v) for v in contorno[s][0])
        fin = tuple(int(v) for v in contorno[e][0])
        valle = tuple(int(v) for v in contorno[f][0])
        angulo = _angulo_en_valle(inicio, fin, valle)
        resultado.append({
            "inicio": inicio,
            "fin": fin,
            "valle": valle,
            "profundidad": profundidad,
            "angulo": angulo,
            "es_dedo": angulo < ANGULO_MAX_DEDOS,
        })
    return resultado


def momentos_hu(contorno):
    """
    7 momentos de Hu: invariantes a traslación, escala y rotación.
    Varían en órdenes de magnitud, por eso se aplica -signo·log10(|h|).
    """
    hu = cv2.HuMoments(cv2.moments(contorno)).flatten()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


def analizar_mano(mascara):
    """
    Analiza la máscara y devuelve un diccionario con los elementos geométricos
    (para dibujarlos) y el vector de características (para clasificar).
    Devuelve None si no hay una mano suficientemente grande.
    """
    contorno = obtener_contorno_mano(mascara)
    if contorno is None:
        return None

    # Envolvente convexa como puntos (para dibujar y medir su área)
    hull = cv2.convexHull(contorno)

    area = cv2.contourArea(contorno)
    area_hull = cv2.contourArea(hull)
    perimetro = cv2.arcLength(contorno, True)
    x, y, w, h = cv2.boundingRect(contorno)
    tamano = max(w, h)

    defectos = obtener_defectos(contorno, tamano)
    huecos_dedos = sum(1 for d in defectos if d["es_dedo"])

    if defectos:
        mas_profundo = max(defectos, key=lambda d: d["profundidad"])
        profundidad_max = mas_profundo["profundidad"] / tamano
        angulo_principal = mas_profundo["angulo"] / 180.0
    else:
        profundidad_max = 0.0
        angulo_principal = 1.0  # sin valles: equivale a un ángulo "plano"

    vector = [
        float(huecos_dedos),
        float(len(defectos)),
        w / float(h),                                   # relación de aspecto
        area / float(w * h),                            # extensión
        area / area_hull if area_hull > 0 else 0.0,     # solidez
        4 * math.pi * area / (perimetro ** 2) if perimetro > 0 else 0.0,
        profundidad_max,
        angulo_principal,
    ]
    vector.extend(float(v) for v in momentos_hu(contorno))

    return {
        "contorno": contorno,
        "hull": hull,
        "defectos": defectos,
        "rectangulo": (x, y, w, h),
        "huecos_dedos": huecos_dedos,
        "vector": np.array(vector, dtype=np.float64),
    }
