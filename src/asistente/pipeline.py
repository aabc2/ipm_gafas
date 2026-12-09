"""Pipeline principal del asistente (imagen o vídeo + voz -> anotado + voz).

    audio ──Whisper──> texto ──router──> intención ──registro──> funcionalidad
                                                                     │
                       ┌────────────┬───────────────┬────────────────┴─┐
                    señales      vehículos       general         somnolencia
                       └────────────┴───────────────┴──────────────────┘
                              imagen anotada + texto ──TTS──> audio

El pipeline no conoce los detalles de ninguna funcionalidad: las busca en el
registro (funcionalidades/__init__.py) y les pasa la imagen o el vídeo.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import asr, tts
from .config import CONFIG, Config
from .funcionalidades import Registro
from .intencion import ResultadoIntencion, detectar_intencion
from .vision import dibujo

AYUDA = ("No te he entendido. Puedes preguntarme qué significa una señal, si puedes "
         "adelantar, aparcar o si tienes prioridad, pedirme que resalte los coches, "
         "que marque cualquier objeto o que te diga qué veo.")


@dataclass
class Resultado:
    transcripcion: str
    intencion: ResultadoIntencion
    respuesta: str
    imagen: np.ndarray                         # BGR anotada
    ruta_imagen: Path | None = None
    ruta_audio: Path | None = None
    tiempos: dict[str, float] = field(default_factory=dict)
    detalles: dict = field(default_factory=dict)

    @property
    def imagen_rgb(self) -> np.ndarray:
        return cv2.cvtColor(self.imagen, cv2.COLOR_BGR2RGB)

    def resumen(self) -> str:
        t = " | ".join(f"{k}: {v:.2f}s" for k, v in self.tiempos.items())
        return (f"Transcripción: {self.transcripcion}\n"
                f"Intención: {self.intencion.intencion.value} ({self.intencion.metodo}) "
                f"-> funcionalidad: {self.intencion.funcionalidad}\n"
                f"Respuesta: {self.respuesta}\nTiempos: {t}")


class Asistente:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        self.registro = Registro(cfg)

    # ------------------------------------------------------------------ #
    def entender(self, audio: str | Path | None = None, texto: str | None = None,
                 tiempos: dict | None = None) -> tuple[str, ResultadoIntencion]:
        """Paso 1-2: voz -> texto -> intención. Se puede pasar texto directamente para probar."""
        t0 = time.perf_counter()
        if texto is None:
            if audio is None:
                raise ValueError("Hace falta audio o texto")
            texto = asr.transcribir(str(audio))
        if tiempos is not None:
            tiempos["asr"] = time.perf_counter() - t0
        return texto, detectar_intencion(texto)

    def procesar(self, imagen: str | Path | np.ndarray, audio: str | Path | None = None,
                 texto: str | None = None, nombre_salida: str | None = None,
                 hablar: bool = True) -> Resultado:
        img = cv2.imread(str(imagen)) if not isinstance(imagen, np.ndarray) else imagen
        if img is None:
            raise FileNotFoundError(imagen)
        tiempos: dict[str, float] = {}
        texto, ri = self.entender(audio, texto, tiempos)

        t0 = time.perf_counter()
        funcionalidad = self.registro.para(ri)
        if funcionalidad is None:
            respuesta, anotada, detalles = AYUDA, img.copy(), {}
        else:
            salida = funcionalidad.imagen(img, ri)
            respuesta, anotada, detalles = salida.respuesta, salida.imagen, salida.detalles
        tiempos["vision+razonamiento"] = time.perf_counter() - t0

        anotada = dibujo.banner(anotada, respuesta, color=dibujo.AZUL)
        res = Resultado(texto, ri, respuesta, anotada, tiempos=tiempos, detalles=detalles)

        nombre = nombre_salida or f"resultado_{int(time.time())}"
        self.cfg.dir_salidas.mkdir(parents=True, exist_ok=True)
        res.ruta_imagen = self.cfg.dir_salidas / f"{nombre}.jpg"
        cv2.imwrite(str(res.ruta_imagen), anotada)
        if hablar:
            t0 = time.perf_counter()
            res.ruta_audio = tts.sintetizar(respuesta, self.cfg.dir_salidas / nombre)
            tiempos["tts"] = time.perf_counter() - t0
        return res

    def procesar_video(self, video: str | Path, audio: str | Path | None = None,
                       texto: str | None = None, nombre_salida: str | None = None,
                       hablar: bool = True):
        from .video import procesar_video

        return procesar_video(self, video, audio, texto, nombre_salida, hablar)
