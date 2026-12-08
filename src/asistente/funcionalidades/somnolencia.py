"""Funcionalidad 4: vigilancia de cabezadas.

Funciona de dos maneras:
- como MONITOR, siempre activo en cualquier vídeo (aviso de seguridad), y
- como funcionalidad pedida («avísame si me duermo»): además dibuja el
  indicador de la mirada y da un resumen al final.
"""
from __future__ import annotations

import numpy as np

from ..config import Config
from ..conocimiento.razonamiento import responder_somnolencia
from ..intencion import ResultadoIntencion
from ..vision import dibujo
from ..vision.somnolencia import DetectorCabezadas, dibujar_indicador
from .base import Aviso, Funcionalidad, ProcesadorVideo, Salida

SOLO_VIDEO = ("Para saber si te estás durmiendo necesito un vídeo: con una sola imagen "
              "no puedo ver cómo se mueve tu cabeza.")
DURACION_BANNER_S = 2.0


class VigilanciaSueno(ProcesadorVideo):
    """Procesador de vídeo de las cabezadas (monitor o sesión)."""

    def __init__(self, cfg: Config, primer_plano: bool = False):
        super().__init__()
        self.cfg = cfg
        self.primer_plano = primer_plano          # True = es lo que ha pedido el usuario
        self.respuesta_al_final = primer_plano    # el resumen solo se sabe al acabar
        self.detector = DetectorCabezadas(cfg)
        self.estado = None
        self._t_aviso, self._txt_aviso = -1e9, ""

    def observar(self, frame: np.ndarray, t: float) -> None:
        self.estado = self.detector.actualizar(frame, t)
        if self.estado.alerta:
            self.avisos.append(Aviso(t, self.estado.alerta, "somnolencia"))
            self._t_aviso, self._txt_aviso = t, self.estado.alerta

    def anotar(self, frame: np.ndarray, t: float) -> np.ndarray:
        if self.primer_plano and self.estado is not None:
            frame = dibujar_indicador(frame, self.estado, self.cfg)
        activa = self.estado is not None and self.estado.alerta_activa
        if t - self._t_aviso <= DURACION_BANNER_S or activa:
            frame = dibujo.banner(frame, self._txt_aviso or "¡Cuidado!", color=dibujo.ROJO)
        return frame

    def respuesta(self) -> str | None:
        cabezadas = self.detector.cabezadas
        if self.primer_plano:
            return responder_somnolencia(cabezadas)
        if cabezadas:
            n = len(cabezadas)
            return f"Además, he detectado {n} cabezada{'s' if n > 1 else ''}: cuidado con el sueño."
        return None


class FuncionalidadSomnolencia(Funcionalidad):
    clave = "somnolencia"
    monitor_propio = "somnolencia"       # su sesión sustituye al monitor siempre activo

    def imagen(self, img: np.ndarray, ri: ResultadoIntencion) -> Salida:
        return Salida(SOLO_VIDEO, img.copy())

    def sesion_video(self, ri: ResultadoIntencion) -> ProcesadorVideo:
        return VigilanciaSueno(self.cfg, primer_plano=True)
