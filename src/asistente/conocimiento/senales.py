"""Base de conocimiento de señales.

- Las 43 clases de GTSRB (señales alemanas, casi idénticas a las españolas;
  entre paréntesis el código español equivalente).
- Señales EXTRA que GTSRB no tiene (aparcamiento), reconocidas con CLIP zero-shot.

Cada señal indica qué permite o prohíbe. Valores: True (permitido / tienes
prioridad), False (prohibido / no tienes prioridad), None (la señal no dice nada).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Senal:
    nombre: str
    explicacion: str
    adelantar: bool | None = None
    prioridad: bool | None = None
    aparcar: bool | None = None
    parar: bool | None = None
    pasar: bool | None = None
    velocidad_max: int | None = None
    fin_limitaciones: bool = False


def velocidad(v: int) -> Senal:
    return Senal(f"Velocidad máxima {v} (R-301)",
                 f"No puedes circular a más de {v} kilómetros por hora.", velocidad_max=v)


GTSRB: dict[int, Senal] = {
    0: velocidad(20), 1: velocidad(30), 2: velocidad(50), 3: velocidad(60), 4: velocidad(70), 5: velocidad(80),
    6: Senal("Fin de velocidad máxima 80 (R-501)", "Termina la limitación de 80 kilómetros por hora.", fin_limitaciones=True),
    7: velocidad(100), 8: velocidad(120),
    9: Senal("Adelantamiento prohibido (R-305)", "Está prohibido adelantar a otros vehículos de motor.", adelantar=False),
    10: Senal("Adelantamiento prohibido para camiones (R-306)", "Los camiones de más de 3,5 toneladas no pueden adelantar. Un turismo sí puede."),
    11: Senal("Intersección con prioridad (P-1)", "En la próxima intersección tienes prioridad sobre los que se incorporen.", prioridad=True),
    12: Senal("Calzada con prioridad (R-3)", "Circulas por una vía con prioridad en las intersecciones.", prioridad=True),
    13: Senal("Ceda el paso (R-1)", "Debes ceder el paso a los vehículos de la otra vía. Para solo si es necesario.", prioridad=False),
    14: Senal("Stop (R-2)", "Detente por completo en la línea y cede el paso antes de continuar.", prioridad=False),
    15: Senal("Circulación prohibida (R-100)", "Prohibida la circulación de cualquier vehículo en ambos sentidos.", pasar=False),
    16: Senal("Prohibido camiones (R-106)", "Prohibido el paso a camiones de más de 3,5 toneladas. Un turismo sí puede pasar."),
    17: Senal("Entrada prohibida (R-101)", "Dirección prohibida: no puedes entrar por esta calle.", pasar=False),
    18: Senal("Otros peligros (P-50)", "Atención: hay un peligro más adelante. Reduce la velocidad."),
    19: Senal("Curva peligrosa a la izquierda (P-13b)", "Se acerca una curva peligrosa hacia la izquierda."),
    20: Senal("Curva peligrosa a la derecha (P-13a)", "Se acerca una curva peligrosa hacia la derecha."),
    21: Senal("Curvas peligrosas (P-14a)", "Se acercan varias curvas peligrosas seguidas."),
    22: Senal("Perfil irregular (P-15)", "La calzada tiene baches o resaltos. Reduce la velocidad."),
    23: Senal("Pavimento deslizante (P-19)", "La calzada puede ser resbaladiza. Evita frenazos bruscos."),
    24: Senal("Estrechamiento por la derecha (P-17a)", "La calzada se estrecha por la derecha."),
    25: Senal("Obras (P-18)", "Hay obras más adelante. Reduce la velocidad y presta atención."),
    26: Senal("Semáforos (P-3)", "Hay un semáforo más adelante. La prioridad la marca el semáforo."),
    27: Senal("Peatones (P-20)", "Zona frecuentada por peatones. Precaución."),
    28: Senal("Niños (P-21)", "Zona con presencia de niños, por ejemplo un colegio. Precaución."),
    29: Senal("Ciclistas (P-22)", "Posible presencia de ciclistas. Déjales al menos un metro y medio al adelantar."),
    30: Senal("Pavimento con hielo o nieve (P-34)", "Puede haber hielo o nieve en la calzada."),
    31: Senal("Animales en libertad (P-24)", "Pueden cruzar animales salvajes."),
    32: Senal("Fin de prohibiciones (R-500)", "Terminan las limitaciones de velocidad y de adelantamiento anteriores.", fin_limitaciones=True),
    33: Senal("Sentido obligatorio derecha", "Solo puedes girar a la derecha.", pasar=True),
    34: Senal("Sentido obligatorio izquierda", "Solo puedes girar a la izquierda.", pasar=True),
    35: Senal("Sentido obligatorio recto", "Solo puedes seguir recto.", pasar=True),
    36: Senal("Recto o derecha", "Solo puedes seguir recto o girar a la derecha.", pasar=True),
    37: Senal("Recto o izquierda", "Solo puedes seguir recto o girar a la izquierda.", pasar=True),
    38: Senal("Paso obligatorio por la derecha (R-401a)", "Debes pasar por la derecha del obstáculo."),
    39: Senal("Paso obligatorio por la izquierda (R-401b)", "Debes pasar por la izquierda del obstáculo."),
    40: Senal("Glorieta (R-402)", "Glorieta obligatoria. Tienen prioridad los vehículos que ya circulan por ella.", prioridad=False),
    41: Senal("Fin de prohibición de adelantar (R-502)", "Ya puedes adelantar si la línea y la visibilidad lo permiten.", adelantar=True, fin_limitaciones=True),
    42: Senal("Fin de prohibición de adelantar camiones (R-503)", "Los camiones ya pueden adelantar.", fin_limitaciones=True),
}

# Señales que NO están en GTSRB: se reconocen con CLIP zero-shot.
# clave -> (prompt en inglés para CLIP, Senal)
EXTRA: dict[str, tuple[str, Senal]] = {
    "no_estacionar": ("a round blue traffic sign with a red border and one red diagonal line, no parking sign",
                      Senal("Estacionamiento prohibido (R-308)", "Puedes parar un momento, pero no aparcar.", aparcar=False, parar=True)),
    "no_parar": ("a round blue traffic sign with a red border and a red X cross, no stopping sign",
                 Senal("Parada y estacionamiento prohibido (R-307)", "No puedes ni parar ni aparcar aquí.", aparcar=False, parar=False)),
    "aparcamiento": ("a square blue traffic sign with a white letter P, parking sign",
                     Senal("Estacionamiento (S-17)", "Zona de aparcamiento: puedes aparcar.", aparcar=True, parar=True)),
}
# Límites de velocidad de GTSRB: clase -> km/h. GTSRB NO tiene 10, 40, 90 ni 110,
# por eso el número se confirma leyéndolo con OCR.
CLASES_VELOCIDAD = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}
VELOCIDADES_VALIDAS = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}

# FAMILIAS de señales (forma + color). CLIP dice a qué familia se parece el
# recorte y se comprueba que coincide con la clase que da la ResNet: si la
# ResNet dice "ciclistas" (triángulo rojo) pero CLIP ve un rectángulo azul,
# hay una contradicción y no nos fiamos (validación cruzada entre dos modelos).
FAMILIAS = {
    "advertencia": "a red and white triangular warning traffic sign",
    "ceda": "an inverted red and white triangle yield sign",
    "velocidad": "a round white traffic sign with a red border and a black number, speed limit",
    "prohibicion": "a round white traffic sign with a red border and a black symbol",
    "entrada_prohibida": "a red circle traffic sign with a white horizontal bar, no entry",
    "obligacion": "a round blue traffic sign with a white arrow",
    "stop": "a red octagonal stop sign",
    "prioridad": "a yellow and white diamond shaped priority road sign",
    "fin": "a round white traffic sign with black diagonal stripes, end of restriction",
}
GTSRB_FAMILIA = {
    **{c: "velocidad" for c in CLASES_VELOCIDAD},
    6: "fin", 32: "fin", 41: "fin", 42: "fin",
    9: "prohibicion", 10: "prohibicion", 15: "prohibicion", 16: "prohibicion",
    17: "entrada_prohibida", 12: "prioridad", 13: "ceda", 14: "stop",
    **{c: "advertencia" for c in [11, *range(18, 32)]},
    **{c: "obligacion" for c in range(33, 41)},
}

# Cosas que el detector confunde con señales pero NO lo son (o señales que no
# sabemos interpretar): si CLIP elige una de estas, la detección se descarta y
# se menciona en la respuesta. prompt -> nombre en español
RECHAZO = {
    "a blue rectangular information traffic sign with white symbols": "una señal informativa azul",
    "a large blue rectangular highway direction sign with city names and arrows": "un panel de dirección",
    "a green rectangular motorway sign with white text": "un panel de autopista",
    "an electronic road information panel with text": "un panel luminoso de información",
    "a toll booth on a highway": "un peaje",
    "a billboard or a shop sign": "un cartel publicitario",
    "a traffic light": "un semáforo",
}
PROMPTS_RECHAZO = list(RECHAZO)
NOMBRES_RECHAZO = list(RECHAZO.values())

# Semáforos: YOLO-World los detecta con el prompt "traffic light" y el color
# se lee con HSV (rojo / ámbar / verde).
SEMAFORO = {
    "rojo": Senal("Semáforo en rojo", "El semáforo está en rojo: debes detenerte.",
                  prioridad=False, pasar=False),
    "ambar": Senal("Semáforo en ámbar", "El semáforo está en ámbar: detente si puedes hacerlo con seguridad.",
                   prioridad=False),
    "verde": Senal("Semáforo en verde", "El semáforo está en verde: puedes pasar si el cruce está despejado.",
                   prioridad=True, pasar=True),
}

# Señales que solo afectan a camiones: clave -> qué prohíben
SOLO_CAMIONES = {"gtsrb:10": "adelantar", "gtsrb:16": "pasar"}
