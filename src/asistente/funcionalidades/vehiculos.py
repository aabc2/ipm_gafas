"""Funcionalidad 2: vehículos y peatones, distancia y aviso de los que se acercan."""
from __future__ import annotations

from functools import cached_property

import numpy as np

from ..conocimiento.razonamiento import responder_vehiculos
from ..intencion import ResultadoIntencion
from ..vision import dibujo
from ..vision.vehiculos import DetectorVehiculos, resaltar
from .base import Aviso, Funcionalidad, ProcesadorVideo, Salida


class FuncionalidadVehiculos(Funcionalidad):
    clave = "vehiculos"

    @cached_property
    def detector(self) -> DetectorVehiculos:
        return DetectorVehiculos(self.cfg)

    def imagen(self, img: np.ndarray, ri: ResultadoIntencion) -> Salida:
        vehiculos = self.detector.detectar(img)
        respuesta = responder_vehiculos(ri.intencion, vehiculos, img.shape[1], self.cfg.distancia_cerca_m)
        return Salida(respuesta, resaltar(img, vehiculos, self.detector), {"vehiculos": vehiculos})

    def sesion_video(self, ri: ResultadoIntencion) -> ProcesadorVideo:
        self.detector.reiniciar_tracking()          # IDs desde cero en cada vídeo
        return _SesionVehiculos(self, ri)


class _SesionVehiculos(ProcesadorVideo):
    def __init__(self, f: FuncionalidadVehiculos, ri: ResultadoIntencion):
        super().__init__()
        self.f, self.ri = f, ri
        self.ultimos: list = []
        self.ancho = 0
        self.avisados: set[int] = set()

    def anotar(self, frame: np.ndarray, t: float) -> np.ndarray:
        self.ancho = frame.shape[1]
        vehiculos = self.f.detector.detectar(frame, track=True, t=t)
        self.ultimos = vehiculos or self.ultimos
        salida = resaltar(frame, vehiculos, self.f.detector)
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
                                         "vehiculos", hablar=False))
        return salida

    def respuesta(self) -> str:
        r = responder_vehiculos(self.ri.intencion, self.ultimos, self.ancho, self.f.cfg.distancia_cerca_m)
        n = len(self.avisados)
        if n:
            r += f" Durante el trayecto he detectado {n} vehículo{'s' if n > 1 else ''} acercándose."
        return r
