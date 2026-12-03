"""Router de intenciones: decide qué quiere el usuario a partir del texto.

Primero se aplican reglas (rápidas, explicables y deterministas). Si ninguna
regla encaja y está activado, se usa un clasificador zero-shot NLI multilingüe
que compara la frase con una descripción de cada intención.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from .config import CONFIG


class Intencion(str, Enum):
    # Funcionalidad 1: señales + razonamiento
    SIGNIFICADO = "significado_senal"
    APARCAR = "puedo_aparcar"
    ADELANTAR = "puedo_adelantar"
    PRIORIDAD = "tengo_prioridad"
    PASAR = "puedo_pasar"
    VELOCIDAD = "velocidad_maxima"
    # Funcionalidad 2: vehículos
    RESALTAR = "resaltar_vehiculos"
    DISTANCIA = "distancia_vehiculos"
    DESCONOCIDA = "desconocida"


FUNCIONALIDAD = {
    Intencion.SIGNIFICADO: 1, Intencion.APARCAR: 1, Intencion.ADELANTAR: 1,
    Intencion.PRIORIDAD: 1, Intencion.PASAR: 1, Intencion.VELOCIDAD: 1,
    Intencion.RESALTAR: 2, Intencion.DISTANCIA: 2,
}

# El orden importa: la primera regla que encaja gana.
REGLAS: list[tuple[Intencion, str]] = [
    (Intencion.DISTANCIA, r"\bdistancia\b|a cuanto (esta|estan|tengo)|(esta|estan|hay).*\b(cerca|lejos)\b|cuantos metros"),
    (Intencion.RESALTAR, r"\b(resalta|resaltame|marca|marcame|senala|ensena|muestra|destaca|ilumina)\w*\b.*\b(coche|vehiculo|camion|moto|bici|autobus|trafico)"),
    (Intencion.APARCAR, r"\b(aparc|estacion|parar aqui|dejar el coche)"),
    (Intencion.ADELANTAR, r"\badelant|cambiar(me)? de carril|cruzar (la )?linea|pisar (la )?linea|\blinea (continua|discontinua)"),
    (Intencion.PRIORIDAD, r"\bprioridad|preferencia|ceder el paso|ceda|quien pasa (primero|antes)|tengo que parar"),
    (Intencion.VELOCIDAD, r"\bvelocidad|a cuanto puedo ir|\blimite\b|km\s*/?\s*h|kilometros por hora|que rapido"),
    (Intencion.PASAR, r"\b(puedo|se puede) (pasar|entrar|girar|torcer|seguir|ir recto|meterme)|direccion prohibida|sentido"),
    (Intencion.SIGNIFICADO, r"\bsenal|significa|que indica|que quiere decir|que pone|explica"),
    (Intencion.RESALTAR, r"\b(coche|coches|vehiculo|vehiculos|camion|moto|trafico)\b"),
]

DESCRIPCIONES_ZS = {
    Intencion.SIGNIFICADO: "preguntar qué significa una señal de tráfico",
    Intencion.APARCAR: "preguntar si se puede aparcar o estacionar",
    Intencion.ADELANTAR: "preguntar si se puede adelantar o cambiar de carril",
    Intencion.PRIORIDAD: "preguntar quién tiene prioridad o preferencia de paso",
    Intencion.PASAR: "preguntar si se puede entrar o pasar por una calle",
    Intencion.VELOCIDAD: "preguntar la velocidad máxima permitida",
    Intencion.RESALTAR: "pedir que se resalten los coches",
    Intencion.DISTANCIA: "preguntar a qué distancia están los coches",
}


@dataclass
class ResultadoIntencion:
    intencion: Intencion
    metodo: str          # "reglas", "zero-shot" o "ninguno"
    confianza: float

    @property
    def funcionalidad(self) -> int | None:
        return FUNCIONALIDAD.get(self.intencion)


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni signos: 'Señal' -> 'senal'."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w\s/]", " ", texto)


def detectar_intencion(texto: str) -> ResultadoIntencion:
    t = normalizar(texto)
    for intencion, patron in REGLAS:
        if re.search(patron, t):
            return ResultadoIntencion(intencion, "reglas", 1.0)
    if CONFIG.usar_zero_shot:
        return _zero_shot(texto)
    return ResultadoIntencion(Intencion.DESCONOCIDA, "ninguno", 0.0)


@lru_cache(maxsize=1)
def _clasificador():
    from transformers import pipeline

    return pipeline("zero-shot-classification", model=CONFIG.zero_shot_modelo,
                    device=0 if CONFIG.device == "cuda" else -1)


def _zero_shot(texto: str, umbral: float = 0.4) -> ResultadoIntencion:
    etiquetas = list(DESCRIPCIONES_ZS.values())
    r = _clasificador()(texto, etiquetas, hypothesis_template="El usuario quiere {}.")
    mejor, score = r["labels"][0], r["scores"][0]
    if score < umbral:
        return ResultadoIntencion(Intencion.DESCONOCIDA, "zero-shot", score)
    intencion = next(k for k, v in DESCRIPCIONES_ZS.items() if v == mejor)
    return ResultadoIntencion(intencion, "zero-shot", score)
