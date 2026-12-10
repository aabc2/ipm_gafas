"""Funcionalidad 3: preguntas libres sobre cualquier escena (visión + lenguaje)."""
from __future__ import annotations

from functools import cached_property

import numpy as np

from .. import traduccion
from ..conocimiento.razonamiento import responder_descripcion, responder_general, responder_pregunta
from ..intencion import Intencion, ResultadoIntencion
from ..vision.general import DetectorGeneral, dibujar_detecciones
from .base import Funcionalidad, ProcesadorVideo, Salida


class FuncionalidadGeneral(Funcionalidad):
    clave = "general"

    @cached_property
    def detector(self) -> DetectorGeneral:
        return DetectorGeneral(self.cfg)

    def describir(self, img: np.ndarray) -> tuple[str, str]:
        """(descripción en español, descripción original en inglés)."""
        en = self.detector.describir(img)
        return traduccion.en_a_es(traduccion.limpiar_descripcion(en)), en

    def preguntar(self, img: np.ndarray, pregunta: str) -> tuple[str, dict]:
        pregunta_en = traduccion.es_a_en(pregunta)
        respuesta_en = self.detector.preguntar(img, pregunta_en)
        respuesta_es = respuesta_en if respuesta_en.replace(".", "").isdigit() else traduccion.en_a_es(respuesta_en)
        return (responder_pregunta(respuesta_en, respuesta_es),
                {"pregunta_en": pregunta_en, "respuesta_en": respuesta_en})

    def imagen(self, img: np.ndarray, ri: ResultadoIntencion) -> Salida:
        if ri.intencion == Intencion.DESCRIBIR:
            es, en = self.describir(img)
            return Salida(responder_descripcion(es), img.copy(), {"descripcion_en": en})
        if ri.intencion == Intencion.PREGUNTA:
            respuesta, detalles = self.preguntar(img, ri.texto)
            return Salida(respuesta, img.copy(), detalles)
        objeto_en = traduccion.es_a_en(ri.objeto)
        dets = self.detector.buscar(img, ri.objeto, objeto_en, contar=ri.intencion == Intencion.CONTAR)
        return Salida(responder_general(ri.intencion, ri.objeto, dets, img.shape[1]),
                      dibujar_detecciones(img, dets), {"objeto_en": objeto_en, "detecciones": dets})

    def sesion_video(self, ri: ResultadoIntencion) -> ProcesadorVideo:
        return _SesionGeneral(self, ri)


class _SesionGeneral(ProcesadorVideo):
    def __init__(self, f: FuncionalidadGeneral, ri: ResultadoIntencion):
        super().__init__()
        self.f, self.ri = f, ri
        self.describir = ri.intencion == Intencion.DESCRIBIR
        self.pregunta = ri.intencion == Intencion.PREGUNTA
        self.objeto_en = None if (self.describir or self.pregunta) else traduccion.es_a_en(ri.objeto)
        self.descripcion: str | None = None
        self.max_a_la_vez = 0

    def anotar(self, frame: np.ndarray, t: float) -> np.ndarray:
        if self.describir or self.pregunta:
            if self.descripcion is None:            # se responde con el primer frame
                self.descripcion = (self.f.preguntar(frame, self.ri.texto)[0] if self.pregunta
                                    else self.f.describir(frame)[0])
            return frame
        dets = self.f.detector.buscar(frame, self.ri.objeto, self.objeto_en,
                                      contar=self.ri.intencion == Intencion.CONTAR)
        self.max_a_la_vez = max(self.max_a_la_vez, len(dets))
        return dibujar_detecciones(frame, dets)

    def respuesta(self) -> str:
        if self.pregunta:
            return self.descripcion or "No sé responder a eso con este vídeo."
        if self.describir:
            return responder_descripcion(self.descripcion or "")
        if self.max_a_la_vez:
            return (f"He marcado «{self.ri.objeto}» en el vídeo: como máximo he visto "
                    f"{self.max_a_la_vez} a la vez.")
        return f"No he encontrado «{self.ri.objeto}» en el vídeo."
