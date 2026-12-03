"""Pipeline principal del asistente (imagen + voz -> imagen anotada + voz).

    audio ──Whisper──> texto ──router──> intención
                                           │
              ┌────────────────────────────┴───────────────────────────┐
     Funcionalidad 1                                         Funcionalidad 2
  YOLO-World (detectar señales)                       YOLO-seg (vehículos + máscaras)
  ResNet18-GTSRB / CLIP (clasificar)                  distancia (pinhole / Depth Anything)
  OpenCV (líneas continua/discontinua)                resaltado (fondo atenuado)
  base de conocimiento + reglas                       reglas de respuesta
              └────────────────────────────┬───────────────────────────┘
                              imagen anotada + texto ──TTS──> audio
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from . import asr, traduccion, tts
from .config import CONFIG, DIR_SALIDAS, Config
from .conocimiento.razonamiento import (responder_descripcion, responder_general, responder_senales,
                                        responder_vehiculos)
from .intencion import Intencion, ResultadoIntencion, detectar_intencion
from .vision import dibujo
from .vision.general import DetectorGeneral, dibujar_detecciones
from .vision.lineas import detectar_lineas, dibujar_lineas
from .vision.senales import DetectorSenales, dibujar_senales
from .vision.vehiculos import DetectorVehiculos, resaltar

AYUDA = ("No te he entendido. Puedes preguntarme qué significa una señal, si puedes "
         "adelantar, aparcar o si tienes prioridad, pedirme que resalte los coches, "
         "que marque cualquier objeto o que te diga qué veo.")
SOLO_VIDEO = ("Para saber si te estás durmiendo necesito un vídeo: con una sola imagen "
              "no puedo ver cómo se mueve tu cabeza.")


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
                f"-> funcionalidad {self.intencion.funcionalidad}\n"
                f"Respuesta: {self.respuesta}\nTiempos: {t}")


class Asistente:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg

    @cached_property
    def senales(self) -> DetectorSenales:
        return DetectorSenales(self.cfg)

    @cached_property
    def vehiculos(self) -> DetectorVehiculos:
        return DetectorVehiculos(self.cfg)

    @cached_property
    def general(self) -> DetectorGeneral:
        return DetectorGeneral(self.cfg)

    def responder_general(self, img: np.ndarray, ri: ResultadoIntencion):
        """Funcionalidad 3. Devuelve (respuesta, imagen anotada, detalles)."""
        if ri.intencion == Intencion.DESCRIBIR:
            desc_en = self.general.describir(img)
            desc_es = traduccion.en_a_es(desc_en)
            return responder_descripcion(desc_es), img.copy(), {"descripcion_en": desc_en}
        objeto_en = traduccion.es_a_en(ri.objeto)
        dets = self.general.buscar(img, ri.objeto, objeto_en)
        respuesta = responder_general(ri.intencion, ri.objeto, dets, img.shape[1])
        return respuesta, dibujar_detecciones(img, dets), {"objeto_en": objeto_en, "detecciones": dets}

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
        detalles: dict = {}
        if ri.funcionalidad == 1:
            senales = self.senales.detectar(img)
            lineas = detectar_lineas(img)
            respuesta = responder_senales(ri.intencion, senales, lineas)
            anotada = dibujar_lineas(img, lineas) if ri.intencion in (Intencion.ADELANTAR, Intencion.APARCAR) else img
            anotada = dibujar_senales(anotada, senales)
            detalles = {"senales": senales, "lineas": lineas}
        elif ri.funcionalidad == 2:
            vehiculos = self.vehiculos.detectar(img)
            respuesta = responder_vehiculos(ri.intencion, vehiculos, img.shape[1], self.cfg.distancia_cerca_m)
            anotada = resaltar(img, vehiculos, self.vehiculos)
            detalles = {"vehiculos": vehiculos}
        elif ri.funcionalidad == 3:
            respuesta, anotada, detalles = self.responder_general(img, ri)
        elif ri.funcionalidad == 4:
            respuesta, anotada = SOLO_VIDEO, img.copy()
        else:
            respuesta, anotada = AYUDA, img.copy()
        tiempos["vision+razonamiento"] = time.perf_counter() - t0

        anotada = dibujo.banner(anotada, respuesta, color=dibujo.AZUL)
        res = Resultado(texto, ri, respuesta, anotada, tiempos=tiempos, detalles=detalles)

        nombre = nombre_salida or f"resultado_{int(time.time())}"
        DIR_SALIDAS.mkdir(exist_ok=True)
        res.ruta_imagen = DIR_SALIDAS / f"{nombre}.jpg"
        cv2.imwrite(str(res.ruta_imagen), anotada)
        if hablar:
            t0 = time.perf_counter()
            res.ruta_audio = tts.sintetizar(respuesta, DIR_SALIDAS / nombre)
            tiempos["tts"] = time.perf_counter() - t0
        return res

    def procesar_video(self, video: str | Path, audio: str | Path | None = None,
                       texto: str | None = None, nombre_salida: str | None = None):
        from .video import procesar_video

        return procesar_video(self, video, audio, texto, nombre_salida)
