"""Funcionalidad 2: riesgo de colisión (geometría 3D y movimiento).

Mientras la F1 lee normas (forma, color y texto de las señales; pintura de
las líneas), esta mide el ESPACIO:
  - Depth Anything V2 da la profundidad en metros de cada píxel.
  - Los obstáculos del pasillo se encuentran por geometría, sin saber qué son
    (vision/riesgo.py); YOLO de segmentación solo les pone nombre.
  - En vídeo, ByteTrack sigue a cada vehículo y se calcula el tiempo hasta el
    choque (TTC = distancia / velocidad de acercamiento).
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

from ..conocimiento.razonamiento import decimal, responder_riesgo, responder_vehiculos
from ..intencion import Intencion, ResultadoIntencion
from ..vision import dibujo
from ..vision.lineas import DetectorCapo
from ..vision.riesgo import AnalizadorRiesgo, SeguidorTTC, limite_inferior, mapa_profundidad, nombrar
from ..vision.vehiculos import DetectorVehiculos, resaltar
from .base import Aviso, Funcionalidad, ProcesadorVideo, Salida


class FuncionalidadRiesgo(Funcionalidad):
    clave = "riesgo"

    @cached_property
    def detector(self) -> DetectorVehiculos:
        return DetectorVehiculos(self.cfg)

    @cached_property
    def analizador(self) -> AnalizadorRiesgo:
        return AnalizadorRiesgo(self.cfg)

    def analizar(self, img: np.ndarray, track=False, t=None, y_capo=None):
        prof = self.analizador.profundidad(img)
        # Distancia de los vehículos con nombre: pinhole (su altura real es conocida).
        # La profundidad se usa para lo que solo ella puede hacer: obstáculos sin clase.
        vehiculos = self.detector.detectar(img, track=track, t=t)
        obstaculos = self.analizador.obstaculos(prof, y_capo)
        nombrar(obstaculos, vehiculos)
        return prof, vehiculos, obstaculos

    def imagen(self, img: np.ndarray, ri: ResultadoIntencion) -> Salida:
        prof, vehiculos, obstaculos = self.analizar(img)
        detalles = {"vehiculos": vehiculos, "obstaculos": obstaculos, "profundidad": prof}
        if ri.intencion == Intencion.RESALTAR:
            respuesta = responder_vehiculos(ri.intencion, vehiculos, img.shape[1], self.cfg.distancia_cerca_m)
            return Salida(respuesta, resaltar(img, vehiculos, self.detector), detalles)
        if ri.intencion == Intencion.DISTANCIA:
            respuesta = responder_vehiculos(ri.intencion, vehiculos, img.shape[1], self.cfg.distancia_cerca_m)
        else:
            respuesta = responder_riesgo(obstaculos, None, self.cfg)
        return Salida(respuesta, mapa_profundidad(img, prof, obstaculos), detalles)

    def sesion_video(self, ri: ResultadoIntencion) -> ProcesadorVideo:
        self.detector.reiniciar_tracking()          # IDs desde cero en cada vídeo
        return _SesionRiesgo(self, ri)


class _SesionRiesgo(ProcesadorVideo):
    def __init__(self, f: FuncionalidadRiesgo, ri: ResultadoIntencion):
        super().__init__()
        self.f, self.ri = f, ri
        self.ultimos: list = []
        self.ancho = 0
        self.avisados: set[int] = set()
        self.capo = DetectorCapo()
        self.ttc = SeguidorTTC()
        self.min_ttc: float | None = None
        self.ultimo_aviso_ttc = -1e9
        self.ultimos_obstaculos: list = []

    def anotar(self, frame: np.ndarray, t: float) -> np.ndarray:
        self.ancho = frame.shape[1]
        y_capo = self.capo.actualizar(frame)
        prof, vehiculos, obstaculos = self.f.analizar(frame, track=True, t=t, y_capo=y_capo)
        self.ultimos = vehiculos or self.ultimos
        self.ultimos_obstaculos = obstaculos
        _, ttc = self.ttc.actualizar(t, obstaculos[0].distancia_m if obstaculos else None)
        if ttc is not None:
            self.min_ttc = ttc if self.min_ttc is None else min(self.min_ttc, ttc)

        if self.ri.intencion == Intencion.RESALTAR:
            salida = resaltar(frame, vehiculos, self.f.detector)
        else:
            salida = mapa_profundidad(frame, prof, obstaculos, y_inf=limite_inferior(y_capo), ttc=ttc)

        if ttc is not None and ttc < self.f.cfg.ttc_aviso_s:
            o = obstaculos[0]
            salida = dibujo.banner(salida, f"¡Frena! {o.nombre} delante: choque en {decimal(ttc)} s")
            if t - self.ultimo_aviso_ttc > 3:
                self.ultimo_aviso_ttc = t
                self.avisos.append(Aviso(t, f"Cuidado, {o.nombre} delante", "riesgo"))
            return salida

        cerca = sorted((v for v in vehiculos if v.se_acerca), key=lambda v: v.distancia_m)
        if cerca:                                   # un solo banner: el más cercano (si no, se pisan)
            v = cerca[0]
            mas = f" (y {len(cerca) - 1} más)" if len(cerca) > 1 else ""
            salida = dibujo.banner(salida, f"¡Cuidado! {v.nombre} acercándose {v.lado(self.ancho)}{mas}")
        for v in cerca:
            if v.id_track not in self.avisados:
                self.avisados.add(v.id_track)
                self.avisos.append(Aviso(t, f"{v.nombre} {v.lado(self.ancho)} a {v.distancia_m:.0f} m, "
                                            f"acercándose a {v.velocidad_acercamiento:.1f} m/s",
                                         "riesgo", hablar=False))
        return salida

    def respuesta(self) -> str:
        if self.ri.intencion == Intencion.RIESGO:
            return responder_riesgo(self.ultimos_obstaculos, self.min_ttc, self.f.cfg, video=True)
        r = responder_vehiculos(self.ri.intencion, self.ultimos, self.ancho, self.f.cfg.distancia_cerca_m)
        n = len(self.avisados)
        if n:
            r += f" Durante el trayecto he detectado {n} vehículo{'s' if n > 1 else ''} acercándose."
        if self.min_ttc is not None and self.min_ttc < self.f.cfg.ttc_aviso_s:
            r += f" En el peor momento, el choque habría sido en {decimal(self.min_ttc)} segundos."
        return r
