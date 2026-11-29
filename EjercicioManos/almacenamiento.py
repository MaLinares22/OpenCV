"""
almacenamiento.py
-----------------
Persistencia de las muestras de entrenamiento en datos/muestras.json.

Formato del archivo (una muestra por línea para que sea legible):
{
  "descripcion": "...",
  "caracteristicas": ["huecos_dedos", "defectos_profundos", ...],
  "muestras": [
    {"etiqueta": "A", "vector": [0.0, 0.0, 0.81, ...]},
    {"etiqueta": "L", "vector": [0.0, 1.0, 1.12, ...]}
  ]
}

En memoria las muestras se manejan como una lista de tuplas (etiqueta, vector).
"""

import json
import os
from collections import Counter

from caracteristicas import NOMBRES_CARACTERISTICAS

DIR_DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos")
RUTA_MUESTRAS = os.path.join(DIR_DATOS, "muestras.json")


def cargar_muestras(ruta=RUTA_MUESTRAS):
    """Lee el JSON y devuelve [(etiqueta, vector), ...]. Lista vacía si no existe."""
    if not os.path.exists(ruta):
        return []
    try:
        with open(ruta, "r", encoding="utf-8") as archivo:
            datos = json.load(archivo)
    except (OSError, json.JSONDecodeError) as error:
        print(f"[AVISO] No se pudo leer {ruta}: {error}")
        return []

    # Si cambió la lista de características, los vectores viejos no son compatibles
    if datos.get("caracteristicas") != NOMBRES_CARACTERISTICAS:
        print("[AVISO] El archivo de datos usa otras características; se ignora.")
        return []

    return [(m["etiqueta"], m["vector"]) for m in datos.get("muestras", [])]


def guardar_muestras(muestras, ruta=RUTA_MUESTRAS):
    """Escribe todas las muestras en el JSON (escritura atómica vía archivo .tmp)."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    lineas = [
        json.dumps({"etiqueta": etiqueta,
                    "vector": [round(float(v), 6) for v in vector]},
                   ensure_ascii=False)
        for etiqueta, vector in muestras
    ]
    contenido = (
        "{\n"
        f'  "descripcion": {json.dumps("Muestras de entrenamiento - Ejercicio 1 senas")},\n'
        f'  "caracteristicas": {json.dumps(NOMBRES_CARACTERISTICAS)},\n'
        '  "muestras": [\n    ' + ",\n    ".join(lineas) + "\n  ]\n}\n"
    )
    temporal = ruta + ".tmp"
    with open(temporal, "w", encoding="utf-8") as archivo:
        archivo.write(contenido)
    os.replace(temporal, ruta)  # evita dejar un archivo corrupto si algo falla


def eliminar_letra(muestras, letra):
    """Devuelve (nueva_lista_sin_la_letra, cantidad_eliminada)."""
    restantes = [(e, v) for e, v in muestras if e != letra]
    return restantes, len(muestras) - len(restantes)


def resumen_por_letra(muestras):
    """Diccionario ordenado {letra: nº de muestras}."""
    return dict(sorted(Counter(e for e, _ in muestras).items()))
