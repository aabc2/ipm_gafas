"""Interfaz común de las funcionalidades del asistente.

Cada funcionalidad (señales, vehículos, general, somnolencia...) es una clase
que sabe responder sobre UNA IMAGEN y crear una SESIÓN DE VÍDEO. El pipeline
no conoce los detalles de ninguna: busca en el registro la que corresponde a
la intención y le pasa el trabajo. Para añadir una funcionalidad nueva basta
con escribir otra clase y registrarla (ver funcionalidades/__init__.py).

En vídeo hay dos tipos de procesadores:
- la SESIÓN de la funcionalidad que se ha pedido ("¿puedo adelantar?");
- los MONITORES, que están siempre activos aunque no se pregunte por ellos
  (por ejemplo, la vigilancia de cabezadas).
Los dos comparten la interfaz ProcesadorVideo.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..intencion import ResultadoIntencion


@dataclass
class Salida:
    """Respuesta a una petición sobre una imagen."""
    respuesta: str
    imagen: np.ndarray                     # BGR anotada
    detalles: dict = field(default_factory=dict)


@dataclass
class Aviso:
    """Aviso que aparece durante un vídeo y se dice en el segundo `t`."""
    t: float
    texto: str
    origen: str
    hablar: bool = True


class ProcesadorVideo:
    """Se le pasan los frames de un vídeo en orden.

    - observar(): TODOS los frames, a resolución original. Para lo que es
      barato y necesita mucha resolución temporal (las cabezadas).
    - anotar(): solo los frames muestreados (`video_fps_proceso`), ya
      redimensionados. Aquí van los modelos pesados y el dibujo.
    - respuesta(): texto final al acabar el vídeo (None = nada que decir).
    Los avisos que surjan se guardan en `self.avisos` (los que tienen
    hablar=True se dicen en su segundo).
    """
    respuesta_al_final: bool = False       # True: la respuesta se dice al acabar, no al empezar

    def __init__(self) -> None:
        self.avisos: list[Aviso] = []

    def observar(self, frame: np.ndarray, t: float) -> None:
        pass

    def anotar(self, frame: np.ndarray, t: float) -> np.ndarray:
        return frame

    def respuesta(self) -> str | None:
        return None


class Funcionalidad(ABC):
    clave: str = ""                        # nombre corto, el mismo que usa intencion.FUNCIONALIDAD
    monitor_propio: str | None = None      # si su sesión ya incluye un monitor, no se duplica

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @abstractmethod
    def imagen(self, img: np.ndarray, ri: ResultadoIntencion) -> Salida:
        """Responde a la petición sobre una imagen BGR."""

    @abstractmethod
    def sesion_video(self, ri: ResultadoIntencion) -> ProcesadorVideo:
        """Crea el procesador que atiende la petición a lo largo de un vídeo."""
