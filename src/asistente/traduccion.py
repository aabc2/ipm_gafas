"""Traducción español <-> inglés.

Los detectores de vocabulario abierto (YOLO-World) y los modelos que
describen imágenes trabajan en inglés, pero el usuario habla en español.

- es -> en: primero un diccionario con los objetos más habituales (rápido,
  determinista y sin errores raros) y, si la palabra no está, el modelo de
  traducción MarianMT Helsinki-NLP/opus-mt-es-en.
- en -> es: MarianMT Helsinki-NLP/opus-mt-en-es (para la descripción de la escena).
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache

from .config import CONFIG

# Sin tildes; en singular.
DICCIONARIO = {
    # personas y animales
    "persona": "person", "peaton": "person", "gente": "person", "hombre": "man", "mujer": "woman",
    "niño": "child", "ciclista": "cyclist", "perro": "dog", "gato": "cat", "pajaro": "bird",
    "caballo": "horse", "vaca": "cow", "oveja": "sheep",
    # vehículos
    "coche": "car", "vehiculo": "vehicle", "camion": "truck", "autobus": "bus", "moto": "motorcycle",
    "motocicleta": "motorcycle", "bicicleta": "bicycle", "bici": "bicycle", "patinete": "scooter",
    "furgoneta": "van", "taxi": "taxi", "tren": "train", "tranvia": "tram",
    # calle y carretera
    "semaforo": "traffic light", "señal": "traffic sign", "señal de stop": "stop sign",
    "paso de peatones": "crosswalk", "farola": "street lamp", "papelera": "trash can",
    "contenedor": "dumpster", "banco": "bench", "arbol": "tree", "cono": "traffic cone",
    "valla": "fence", "bache": "pothole", "boca de incendios": "fire hydrant", "parquimetro": "parking meter",
    "cartel": "billboard", "edificio": "building", "puerta": "door", "ventana": "window",
    # objetos y casa
    "mesa": "table", "silla": "chair", "sofa": "couch", "cama": "bed", "planta": "potted plant",
    "maceta": "potted plant", "botella": "bottle", "vaso": "cup", "taza": "cup", "copa": "wine glass",
    "plato": "plate", "bol": "bowl", "cuenco": "bowl", "cuchillo": "knife", "tenedor": "fork",
    "cuchara": "spoon", "televisor": "tv", "television": "tv", "portatil": "laptop",
    "ordenador": "computer", "movil": "cell phone", "telefono": "cell phone", "teclado": "keyboard",
    "raton": "computer mouse", "libro": "book", "reloj": "clock", "mochila": "backpack",
    "bolso": "handbag", "maleta": "suitcase", "paraguas": "umbrella", "llaves": "keys",
    "llave": "key", "gafas": "glasses", "pelota": "ball", "puzzle": "puzzle", "nevera": "refrigerator",
    "horno": "oven", "microondas": "microwave", "fregadero": "sink",
}


def _sin_tildes(texto: str) -> str:
    return "".join(c if c == "ñ" else unicodedata.normalize("NFD", c)[0] for c in texto.lower())


def _singulares(palabra: str):
    """Candidatos en singular: 'coches' -> 'coche', 'camiones' -> 'camion'."""
    yield palabra
    if palabra.endswith("es"):
        yield palabra[:-2]
    if palabra.endswith("s"):
        yield palabra[:-1]


def es_a_en(texto: str) -> str:
    """'peatones' -> 'person', 'papelera' -> 'trash can', 'bicicleta roja' -> (MarianMT)."""
    t = _sin_tildes(texto).strip()
    for candidato in _singulares(t):
        if candidato in DICCIONARIO:
            return DICCIONARIO[candidato]
    return _marian(CONFIG.traductor_es_en, texto)


def en_a_es(texto: str) -> str:
    return _marian(CONFIG.traductor_en_es, texto)


@lru_cache(maxsize=2)
def _modelo(nombre: str):
    from transformers import MarianMTModel, MarianTokenizer

    return MarianTokenizer.from_pretrained(nombre), MarianMTModel.from_pretrained(nombre).eval()


def _marian(nombre: str, texto: str) -> str:
    import torch

    tokenizer, modelo = _modelo(nombre)
    with torch.no_grad():
        salida = modelo.generate(**tokenizer([texto], return_tensors="pt", padding=True), max_new_tokens=60)
    return tokenizer.decode(salida[0], skip_special_tokens=True).strip()
