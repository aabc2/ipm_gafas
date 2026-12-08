"""Funcionalidad 1: señales de tráfico + líneas + "¿puedo...?"."""
from __future__ import annotations

from collections import Counter
from functools import cached_property

import numpy as np

from ..conocimiento.razonamiento import responder_senales
from ..intencion import Intencion, ResultadoIntencion
from ..vision.lineas import DetectorCapo, Linea, SuavizadorLineas, detectar_lineas, dibujar_lineas
from .base import Funcionalidad, ProcesadorVideo, Salida

# Preguntas en las que importa ver las líneas de la calzada
CON_LINEAS = (Intencion.ADELANTAR, Intencion.APARCAR)


class FuncionalidadSenales(Funcionalidad):
    clave = "senales"

    @cached_property
    def detector(self):
        from ..vision.senales import DetectorSenales     # importa PyTorch: solo si se usa

        return DetectorSenales(self.cfg)

    def imagen(self, img: np.ndarray, ri: ResultadoIntencion) -> Salida:
        from ..vision.senales import dibujar_senales

        senales = self.detector.detectar(img)
        lineas = detectar_lineas(img) if self.detector.es_calzada(img) else []
        respuesta = responder_senales(ri.intencion, senales, lineas)
        anotada = dibujar_lineas(img, lineas) if ri.intencion in CON_LINEAS else img
        return Salida(respuesta, dibujar_senales(anotada, senales), {"senales": senales, "lineas": lineas})

    def sesion_video(self, ri: ResultadoIntencion) -> ProcesadorVideo:
        return _SesionSenales(self, ri)


class _SesionSenales(ProcesadorVideo):
    """Acumula las señales vistas (solo cuentan las de >= 2 frames) y vota las líneas."""

    def __init__(self, f: FuncionalidadSenales, ri: ResultadoIntencion):
        super().__init__()
        self.f, self.ri = f, ri
        self.vistas: Counter = Counter()
        self.mejores: dict = {}
        self.suavizador = SuavizadorLineas()
        self.capo = DetectorCapo()

    def anotar(self, frame: np.ndarray, t: float) -> np.ndarray:
        from ..vision.senales import dibujar_senales

        senales = self.f.detector.detectar(frame)
        for s in senales:
            self.vistas[s.clave] += 1
            if s.clave not in self.mejores or s.confianza > self.mejores[s.clave].confianza:
                self.mejores[s.clave] = s
        y_capo = self.capo.actualizar(frame)
        lineas = self.suavizador.actualizar(
            detectar_lineas(frame, y_capo) if self.f.detector.es_calzada(frame) else [])
        salida = dibujar_lineas(frame, lineas) if self.ri.intencion in CON_LINEAS else frame
        return dibujar_senales(salida, senales)

    def respuesta(self) -> str:
        fiables = ([s for k, s in self.mejores.items() if self.vistas[k] >= 2]
                   or list(self.mejores.values()))
        lineas = [Linea(lado, self.suavizador.tipo(lado), "blanca", 0.0, 0, (0, 0), (0, 0))
                  for lado in ("izquierda", "derecha")]
        return responder_senales(self.ri.intencion, fiables, lineas)
