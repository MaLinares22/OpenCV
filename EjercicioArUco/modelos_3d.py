"""
modelos_3d.py
-------------
Definición de los modelos 3D como listas de vértices y caras (polígonos convexos).

Unidades: 1.0 = lado del marcador. El marcador ocupa x, y en [-0.5, 0.5] y
los modelos "crecen" hacia +Z (saliendo del marcador hacia la cámara).

Modelos:
    ID 0 -> Pirámide Maya escalonada (modelo autóctono): 6 niveles de piedra,
            escalinatas en los 4 lados y templo superior de terracota y jade.
    ID 1 -> Cubo con caras de colores (+ ejes XYZ).
    ID 2 -> Cristal de jade (bipirámide octogonal) que gira y flota.
"""

from dataclasses import dataclass

import numpy as np

# Paleta (BGR)
PIEDRA = (150, 175, 190)
PIEDRA_OSCURA = (115, 140, 155)
PIEDRA_CLARA = (180, 205, 218)
ESCALERA = (140, 190, 225)
TERRACOTA = (50, 90, 190)
JADE = (110, 165, 40)
JADE_CLARO = (150, 210, 90)
JADE_OSCURO = (70, 110, 20)
PUERTA = (30, 30, 40)


@dataclass
class Cara:
    indices: tuple   # índices de vértices (polígono convexo)
    color: tuple     # color base BGR


@dataclass
class Modelo:
    nombre: str
    vertices: np.ndarray     # (N, 3) en coordenadas del marcador
    caras: list              # lista de Cara
    velocidad_giro: float = 0.0  # grados/segundo cuando la animación está activa
    flota: bool = False          # sube y baja suavemente al animarse
    ejes: bool = False           # dibujar siempre los ejes XYZ


class Constructor:
    """Ayudante para armar modelos cara por cara (cada cara trae sus vértices)."""

    def __init__(self):
        self.vertices = []
        self.caras = []
        self.giro = 0  # cuartos de vuelta en Z aplicados a las caras siguientes

    def cara(self, puntos, color):
        for _ in range(self.giro % 4):                 # rotar 90° en Z
            puntos = [(-y, x, z) for x, y, z in puntos]
        base = len(self.vertices)
        self.vertices.extend(puntos)
        self.caras.append(Cara(tuple(range(base, base + len(puntos))), color))

    def caja(self, x0, x1, y0, y1, z0, z1, color, tapa=True, base=False, colores=None):
        """Prisma rectangular. 'colores' permite un color distinto por cara."""
        c = colores or {}
        self.cara([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], c.get("frente", color))
        self.cara([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], c.get("atras", color))
        self.cara([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], c.get("izquierda", color))
        self.cara([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], c.get("derecha", color))
        if tapa:
            self.cara([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], c.get("tapa", color))
        if base:
            self.cara([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], c.get("base", color))

    def anillo(self, ext, intr, z, color):
        """Terraza: marco cuadrado entre dos medios-lados (4 trapecios).
        Se usa en vez de una tapa completa para que el algoritmo del pintor
        no tape el nivel de arriba con la tapa del nivel de abajo."""
        e, i = ext, intr
        self.cara([(-e, -e, z), (e, -e, z), (i, -i, z), (-i, -i, z)], color)
        self.cara([(e, -e, z), (e, e, z), (i, i, z), (i, -i, z)], color)
        self.cara([(e, e, z), (-e, e, z), (-i, i, z), (i, i, z)], color)
        self.cara([(-e, e, z), (-e, -e, z), (-i, -i, z), (-i, i, z)], color)

    def construir(self, nombre, **opciones):
        return Modelo(nombre, np.array(self.vertices, dtype=np.float64), self.caras, **opciones)


def crear_piramide_maya(niveles=6, ancho_base=0.92, ancho_cima=0.38, alto_nivel=0.075):
    """Pirámide escalonada estilo El Castillo (Chichén Itzá)."""
    c = Constructor()
    anchos = [ancho_base - (ancho_base - ancho_cima) * i / (niveles - 1) for i in range(niveles)]

    # 1) Cuerpos escalonados: paredes laterales + terraza de cada nivel
    for i, ancho in enumerate(anchos):
        m, z0, z1 = ancho / 2, i * alto_nivel, (i + 1) * alto_nivel
        color = PIEDRA if i % 2 == 0 else PIEDRA_OSCURA     # franjas alternadas
        c.caja(-m, m, -m, m, z0, z1, color, tapa=False)
        if i < niveles - 1:
            c.anillo(m, anchos[i + 1] / 2, z1, PIEDRA_CLARA)
        else:
            c.cara([(-m, -m, z1), (m, -m, z1), (m, m, z1), (-m, m, z1)], PIEDRA_CLARA)

    # 2) Escalinatas en los 4 lados: un peldaño por nivel, sobre la terraza inferior
    medio_ancho_escalera = 0.075
    for lado in range(4):
        c.giro = lado
        for i in range(niveles):
            exterior = anchos[i - 1] / 2 if i > 0 else anchos[0] / 2 + 0.07
            interior = anchos[i] / 2
            c.caja(-medio_ancho_escalera, medio_ancho_escalera, -exterior, -interior,
                   i * alto_nivel, (i + 1) * alto_nivel, ESCALERA)
    c.giro = 0

    # 3) Templo superior: muros de terracota, techo y crestería de jade, puerta
    z_cima = niveles * alto_nivel
    tx, ty, alto_templo = 0.13, 0.11, 0.15
    c.caja(-tx, tx, -ty, ty, z_cima, z_cima + alto_templo, TERRACOTA,
           colores={"tapa": JADE})
    # Puerta: centrada en altura con el muro y un poco por delante, para que
    # el pintor la dibuje después del muro (su centro queda más cerca)
    yp, z_a, z_b = -ty - 0.01, z_cima + 0.02, z_cima + 0.13
    c.cara([(-0.045, yp, z_a), (0.045, yp, z_a), (0.045, yp, z_b), (-0.045, yp, z_b)], PUERTA)
    z_techo = z_cima + alto_templo
    c.caja(-0.10, 0.10, 0.0, 0.04, z_techo, z_techo + 0.08, JADE_OSCURO)  # crestería

    return c.construir("Piramide Maya", velocidad_giro=20.0)


def crear_cubo(lado=1.0):
    """Cubo apoyado sobre el marcador, cada cara de un color."""
    c = Constructor()
    m = lado / 2
    colores = {"frente": (0, 0, 220), "atras": (0, 200, 0), "izquierda": (220, 0, 0),
               "derecha": (0, 220, 220), "tapa": (220, 0, 220), "base": (220, 220, 0)}
    c.caja(-m, m, -m, m, 0.0, lado, (200, 200, 200), base=True, colores=colores)
    return c.construir("Cubo XYZ", velocidad_giro=30.0, ejes=True)


def crear_cristal(lados=8, radio=0.28, z_centro=0.5, z_arriba=0.9, z_abajo=0.2):
    """Bipirámide (dos conos unidos) que gira y flota sobre el marcador."""
    c = Constructor()
    angulos = np.linspace(0, 2 * np.pi, lados, endpoint=False)
    anillo = [(radio * np.cos(a), radio * np.sin(a), z_centro) for a in angulos]
    for k in range(lados):
        p, q = anillo[k], anillo[(k + 1) % lados]
        c.cara([p, q, (0.0, 0.0, z_arriba)], JADE_CLARO if k % 2 == 0 else JADE)
        c.cara([q, p, (0.0, 0.0, z_abajo)], JADE if k % 2 == 0 else JADE_OSCURO)
    return c.construir("Cristal de jade", velocidad_giro=60.0, flota=True)


# Modelos indexados por ID de marcador (se construyen una sola vez)
MODELOS = [crear_piramide_maya(), crear_cubo(), crear_cristal()]


def modelo_para_id(id_marcador, desplazamiento=0):
    """ID 0/1/2 -> pirámide/cubo/cristal. 'desplazamiento' (tecla n) rota la asignación.
    Cualquier otro ID también recibe un modelo (módulo 3)."""
    return MODELOS[(id_marcador + desplazamiento) % len(MODELOS)]
