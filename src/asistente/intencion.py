"""Router de intenciones: decide qué quiere el usuario a partir del texto.

Primero se aplican reglas (rápidas, explicables y deterministas). Si ninguna
regla encaja y está activado, se usa un clasificador zero-shot NLI multilingüe
que compara la frase con una descripción de cada intención.

Para las peticiones generales («márcame la papelera», «¿cuántas personas
hay?») también se extrae el OBJETO del que se habla.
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
    # Funcionalidad 2: riesgo de colisión (profundidad y movimiento)
    RIESGO = "riesgo_colision"
    RESALTAR = "resaltar_vehiculos"
    DISTANCIA = "distancia_vehiculos"
    # Funcionalidad 3: cualquier objeto y escena (generalización)
    BUSCAR = "buscar_objeto"
    CONTAR = "contar_objetos"
    DESCRIBIR = "describir_escena"
    PREGUNTA = "pregunta_libre"
    # Funcionalidad 4: somnolencia (solo vídeo)
    SOMNOLENCIA = "vigilar_somnolencia"
    DESCONOCIDA = "desconocida"


# Intención -> clave de la funcionalidad que la atiende (ver funcionalidades/__init__.py)
FUNCIONALIDAD = {
    Intencion.SIGNIFICADO: "senales", Intencion.APARCAR: "senales", Intencion.ADELANTAR: "senales",
    Intencion.PRIORIDAD: "senales", Intencion.PASAR: "senales", Intencion.VELOCIDAD: "senales",
    Intencion.RIESGO: "riesgo", Intencion.RESALTAR: "riesgo", Intencion.DISTANCIA: "riesgo",
    Intencion.BUSCAR: "general", Intencion.CONTAR: "general", Intencion.DESCRIBIR: "general",
    Intencion.PREGUNTA: "general",
    Intencion.SOMNOLENCIA: "somnolencia",
}

# Palabras que identifican a los usuarios de la vía de la funcionalidad 2.
_VIA = r"(coche|vehiculo|camion|moto|bici|autobus|peaton|persona|alguien|nadie|gente)"

# El orden importa: la primera regla que encaja gana. Las específicas de
# conducción van antes que las generales (BUSCAR / CONTAR).
REGLAS: list[tuple[Intencion, str]] = [
    (Intencion.SOMNOLENCIA, r"\b(dorm|durm|duerm|sueno|somnolen|cabezada|cabecea|cansad)\w*"),
    (Intencion.RIESGO, r"\b(chocar|choco|choque|chocamos|colision|atropell|estrell)\w*"
                       r"|frenar a tiempo|\bobstaculo|\bhay algo (delante|en medio|en el camino)"
                       r"|tengo (espacio|sitio|hueco) (delante|para frenar)|\bes seguro (seguir|avanzar)|\bpeligro\b"),
    (Intencion.DESCRIBIR, r"\bque (ves|hay delante|tengo delante|hay alrededor|esta pasando)\b|\bdescrib\w*"
                          r"|\bque hay en (la |esta )?(imagen|escena|foto)"),
    # "cerca"/"lejos" solo cuenta como distancia si se habla de vehículos o personas
    # ("¿Hay una señal de stop cerca?" NO es una pregunta de distancia).
    (Intencion.DISTANCIA, r"\bdistancia\b|a cuanto (esta|estan|tengo)|cuantos metros"
                          rf"|^(?=.*\b(cerca|lejos)\b)(?=.*\b{_VIA}\w*)"),
    (Intencion.RESALTAR, r"\b(resalta|resaltame|marca|marcame|senala|ensena|muestra|destaca|ilumina)\w*\b.*"
                         r"\b(coche|vehiculo|camion|moto|bici|autobus|trafico)"),
    (Intencion.APARCAR, r"\b(aparc|estacion|parar aqui|dejar el coche)"),
    (Intencion.ADELANTAR, r"\badelant|cambiar(me)? de carril|cruzar (la )?linea|pisar (la )?linea"
                          r"|\blinea\b.*\b(continua|discontinua)\b|\b(continua|discontinua)\b.*\blinea\b"),
    (Intencion.PRIORIDAD, r"\bprioridad|preferencia|ceder el paso|ceda|quien pasa (primero|antes)|tengo que parar"),
    (Intencion.VELOCIDAD, r"\bvelocidad|a cuanto puedo ir|\blimite\b|km\s*/?\s*h|kilometros por hora|que rapido"),
    (Intencion.PASAR, r"\b(puedo|se puede) (pasar|entrar|girar|torcer|seguir|ir recto|meterme)|direccion prohibida|sentido|\bsemaforo (esta|en)\b"),
    # «Cuenta los coches», «¿Puedes contar las personas?» (pero no «cuéntame qué significa...»)
    (Intencion.CONTAR, r"\bcuant[oa]s\b|\b(cuenta|cuentame|contar|contad|contadme)\s+(los|las|todos|todas|cuant\w*)\b"),
    (Intencion.SIGNIFICADO, r"\bsenal|significa|que indica|que quiere decir|que pone|explica"),
    (Intencion.BUSCAR, r"\b(marca|senala|busca|encuentra|localiza|resalta|ensena|muestra)\w*\b"
                       r"|\bdonde (esta|estan|hay)\b|^\s*hay\b|\bhay (algun|alguna|alguien|un|una|unos|unas)\b"
                       r"|\b(ves|veis|ver|detectas|distingues) (algun|alguna|algunos|algunas|un|una|unos|unas|el|la|los|las)\b"),
    (Intencion.RESALTAR, r"\b(coche|coches|vehiculo|vehiculos|camion|moto|trafico)\b"),
]
# Preguntas abiertas sobre la escena: las responde BLIP-VQA (funcionalidad 3).
# Van antes que CONTAR, SIGNIFICADO, BUSCAR y la última de RESALTAR para que
# «¿De qué color es el coche?» no se tome como «resalta los coches».
_REGLA_PREGUNTA = (Intencion.PREGUNTA,
                   r"\b(de )?que color\b|\bes de (dia|noche)\b|\b(llueve|lloviendo|nieva|nevando|niebla)\b"
                   r"|\bque tiempo hace\b|\bque (tipo|clase|marca) de\b|\bque es (eso|esto|aquello)\b"
                   r"|\bque (lleva|llevan|hace|hacen|estan haciendo|esta haciendo)\b|\bcual es\b|\bquien (va|hay|esta|conduce|lleva)\b"
                   r"|\b(esta|estan) (abiert|cerrad|encendid|apagad|vaci|llen|mojad|sec)\w*")
REGLAS.insert(next(i for i, (it, _) in enumerate(REGLAS) if it == Intencion.CONTAR), _REGLA_PREGUNTA)

# Si ninguna regla encaja pero es una pregunta («¿...?»), se trata como pregunta libre.
_ES_PREGUNTA = r"^\s*¿|\?\s*$"

DESCRIPCIONES_ZS = {
    Intencion.SIGNIFICADO: "preguntar qué significa una señal de tráfico",
    Intencion.APARCAR: "preguntar si se puede aparcar o estacionar",
    Intencion.ADELANTAR: "preguntar si se puede adelantar o cambiar de carril",
    Intencion.PRIORIDAD: "preguntar quién tiene prioridad o preferencia de paso",
    Intencion.PASAR: "preguntar si se puede entrar o pasar por una calle",
    Intencion.VELOCIDAD: "preguntar la velocidad máxima permitida",
    Intencion.RESALTAR: "pedir que se resalten los coches",
    Intencion.DISTANCIA: "preguntar a qué distancia están los coches",
    Intencion.RIESGO: "preguntar si va a chocar o si hay un obstáculo delante",
    Intencion.DESCRIBIR: "pedir que se describa lo que se ve",
    Intencion.PREGUNTA: "hacer una pregunta concreta sobre la imagen, como el color o el tiempo",
    Intencion.SOMNOLENCIA: "pedir que vigile si se queda dormido al volante",
}


@dataclass
class ResultadoIntencion:
    intencion: Intencion
    metodo: str          # "reglas", "zero-shot" o "ninguno"
    confianza: float
    objeto: str | None = None   # BUSCAR / CONTAR: de qué objeto se habla ("papelera")
    texto: str = ""             # la frase original (la pregunta libre se le pasa tal cual a VQA)

    @property
    def funcionalidad(self) -> str | None:
        return FUNCIONALIDAD.get(self.intencion)


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni signos: 'Señal' -> 'senal'."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w\s/]", " ", texto)


def detectar_intencion(texto: str) -> ResultadoIntencion:
    r = _detectar(texto)
    r.texto = texto
    return r


def _detectar(texto: str) -> ResultadoIntencion:
    t = normalizar(texto)
    for intencion, patron in REGLAS:
        if re.search(patron, t):
            objeto = extraer_objeto(texto) if intencion in (Intencion.BUSCAR, Intencion.CONTAR) else None
            if intencion in (Intencion.BUSCAR, Intencion.CONTAR) and not objeto:
                continue    # "¿Hay...?" sin objeto: que lo intente otra regla
            return ResultadoIntencion(intencion, "reglas", 1.0, objeto)
    if CONFIG.usar_zero_shot:
        r = _zero_shot(texto)
        if r.intencion != Intencion.DESCONOCIDA:
            return r
    if re.search(_ES_PREGUNTA, texto) and len(t.split()) >= 2:
        return ResultadoIntencion(Intencion.PREGUNTA, "reglas", 0.5)
    return ResultadoIntencion(Intencion.DESCONOCIDA, "ninguno", 0.0)


# ------------------------------------------------------------------------ #
#  Extracción del objeto ("Márcame la papelera roja" -> "papelera roja")
# ------------------------------------------------------------------------ #
# Los patrones se aplican sobre el texto SIN tildes (pero con ñ), y con las
# posiciones encontradas se recorta el texto original, para devolver el objeto
# tal como lo dijo el usuario ("peatón", no "peaton").
_PREFIJOS = [
    r"^(por favor\s+)?((me\s+)?puedes\s+|podrias\s+)?"
    r"(marca|señala|busca|encuentra|localiza|resalta|enseña|muestra)(me|mela|melo|melos|melas)?\b",
    r"^(por favor\s+)?((me\s+)?puedes\s+|podrias\s+)?(cuenta|cuentame|contar|contad|contadme)\b",
    r"^(dime\s+)?donde\s+(esta|estan|hay)\b",
    r"^(dime\s+)?(cuantos|cuantas)\b",
    r"^((me\s+)?puedes\s+|podrias\s+)?(ves|veis|ver|detectas|distingues|hay)\b",
]
# Lo que va detrás del objeto y no forma parte de él ("... hay en la calle").
_CORTES = r"\s(hay|ves|veo|en|por|que|cerca|delante|aqui|ahi|alli|a la (izquierda|derecha))\b"
_DETERMINANTES = {"el", "la", "los", "las", "un", "una", "unos", "unas", "algun", "alguna",
                  "algunos", "algunas", "todos", "todas", "ese", "esa", "esos", "esas", "este",
                  "esta", "estos", "estas", "mi", "mis", "tu", "tus", "otro", "otra", "cada"}


def _sin_tildes(texto: str) -> str:
    """Quita tildes carácter a carácter (misma longitud) y conserva la ñ."""
    return "".join(c if c == "ñ" else unicodedata.normalize("NFD", c)[0] for c in texto)


def extraer_objeto(texto: str) -> str | None:
    t = re.sub(r"[¿?¡!.,;:«»\"]", " ", texto.lower())
    t = re.sub(r"\s+", " ", t).strip()
    for p in _PREFIJOS:
        m = re.match(p, _sin_tildes(t))
        if m:
            t = t[m.end():].strip()
    m = re.search(_CORTES, _sin_tildes(t))
    if m:
        t = t[:m.start()].strip()
    palabras = t.split()
    while palabras and _sin_tildes(palabras[0]) in _DETERMINANTES:
        palabras.pop(0)
    objeto = " ".join(palabras)
    return objeto or None


# ------------------------------------------------------------------------ #
@lru_cache(maxsize=1)
def _clasificador():
    from .herramientas import preparar_transformers
    preparar_transformers()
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
