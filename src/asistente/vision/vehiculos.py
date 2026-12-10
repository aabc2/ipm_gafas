"""Funcionalidad 2: detección, resaltado y distancia aproximada de vehículos.

Detección + máscaras: YOLO de segmentación (clases COCO).
Distancia, dos métodos para comparar en la memoria:
  - "pinhole": modelo de cámara estenopeica. Si conocemos la altura real de
    un objeto (H) y la focal en píxeles (f), su distancia es d = H * f / h_px.
    Se usa la ALTURA de la caja y no la anchura porque un coche visto de lado
    es mucho más ancho que visto de frente, pero mide lo mismo de alto.
  - "depth": profundidad monocular métrica con Depth Anything V2 (mediana de
    la profundidad dentro de la máscara del vehículo).
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from ..config import CONFIG, Config
from . import dibujo

# id COCO -> (nombre, altura real aproximada en metros). Incluye a los peatones:
# son los usuarios más vulnerables y lo primero que interesa ver al conducir.
VEHICULOS_COCO = {
    0: ("peatón", 1.7),
    1: ("bicicleta", 1.7),   # con ciclista
    2: ("coche", 1.5),
    3: ("moto", 1.5),        # con motorista
    5: ("autobús", 3.2),
    7: ("camión", 3.5),
}


@dataclass
class Vehiculo:
    clase: int
    nombre: str
    confianza: float
    caja: tuple[float, float, float, float]
    mascara: np.ndarray | None = None     # bool (H, W)
    distancia_m: float | None = None
    id_track: int | None = None
    se_acerca: bool = False
    velocidad_acercamiento: float = 0.0   # m/s (positivo = se acerca)

    def lado(self, ancho_img: int) -> str:
        cx = (self.caja[0] + self.caja[2]) / 2
        if cx < ancho_img / 3:
            return "a la izquierda"
        if cx > 2 * ancho_img / 3:
            return "a la derecha"
        return "delante"


class DetectorVehiculos:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        # historial de distancias por id de tracking (para vídeo)
        self._historial: dict[int, deque] = defaultdict(lambda: deque(maxlen=10))

    @cached_property
    def yolo(self):
        from ultralytics import YOLO

        return YOLO(self.cfg.yolo_seg_modelo)

    @cached_property
    def depth(self):
        from ..herramientas import preparar_transformers
        preparar_transformers()
        from transformers import pipeline

        return pipeline("depth-estimation", model=self.cfg.depth_modelo,
                        device=0 if self.cfg.device == "cuda" else -1)

    def reiniciar_tracking(self) -> None:
        self._historial.clear()
        if "yolo" in self.__dict__:      # nuevo vídeo -> IDs desde cero
            del self.__dict__["yolo"]

    # ------------------------------------------------------------------ #
    def detectar(self, img: np.ndarray, track: bool = False, t: float | None = None,
                 prof: np.ndarray | None = None) -> list[Vehiculo]:
        """Detecta vehículos. Con track=True (vídeo) mantiene IDs entre frames
        con ByteTrack y calcula si cada vehículo se acerca (t = segundo del frame).
        `prof`: mapa de profundidad ya calculado; si se da, la distancia sale de él."""
        kwargs = dict(classes=list(VEHICULOS_COCO), conf=self.cfg.conf_vehiculos,
                      device=self.cfg.device, verbose=False, retina_masks=True)
        if track:
            r = self.yolo.track(img, persist=True, tracker="bytetrack.yaml", **kwargs)[0]
        else:
            r = self.yolo.predict(img, **kwargs)[0]

        if r.boxes is None or len(r.boxes) == 0:
            return []
        cajas = r.boxes.xyxy.cpu().numpy()
        clases = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if (track and r.boxes.id is not None) else [None] * len(cajas)
        mascaras = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else [None] * len(cajas)

        vehiculos = []
        for caja, cls, conf, id_, m in zip(cajas, clases, confs, ids, mascaras):
            if m is not None and m.shape != img.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0])) > 0
            vehiculos.append(Vehiculo(cls, VEHICULOS_COCO[cls][0], float(conf),
                                      tuple(map(float, caja)), m, id_track=id_))

        self._calcular_distancias(img, vehiculos, prof)
        if track and t is not None:
            self._calcular_acercamiento(vehiculos, t)
        return vehiculos

    # ------------------------------------------------------------------ #
    def focal_px(self, ancho_img: int) -> float:
        """Focal en píxeles a partir del campo de visión horizontal."""
        return (ancho_img / 2) / math.tan(math.radians(self.cfg.fov_horizontal_grados) / 2)

    def _calcular_distancias(self, img: np.ndarray, vehiculos: list[Vehiculo],
                             prof: np.ndarray | None = None) -> None:
        if not vehiculos:
            return
        if prof is not None or self.cfg.metodo_distancia == "depth":
            if prof is None:
                from PIL import Image

                out = self.depth(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                prof = out["predicted_depth"].squeeze().cpu().numpy()
                prof = cv2.resize(prof, (img.shape[1], img.shape[0]))
            for v in vehiculos:
                if v.mascara is not None and v.mascara.any():
                    v.distancia_m = float(np.median(prof[v.mascara]))
                else:
                    x1, y1, x2, y2 = map(int, v.caja)
                    v.distancia_m = float(np.median(prof[y1:y2, x1:x2]))
        else:
            f = self.focal_px(img.shape[1])
            for v in vehiculos:
                alto_px = max(1.0, v.caja[3] - v.caja[1])
                v.distancia_m = VEHICULOS_COCO[v.clase][1] * f / alto_px

    def _calcular_acercamiento(self, vehiculos: list[Vehiculo], t: float) -> None:
        for v in vehiculos:
            if v.id_track is None or v.distancia_m is None:
                continue
            h = self._historial[v.id_track]
            h.append((t, v.distancia_m))
            if len(h) >= 3:
                (t0, d0), (t1, d1) = h[0], h[-1]
                if t1 > t0:
                    v.velocidad_acercamiento = (d0 - d1) / (t1 - t0)
                    v.se_acerca = (v.velocidad_acercamiento > self.cfg.umbral_acercamiento_mps
                                   and v.distancia_m < self.cfg.distancia_media_m)

    # ------------------------------------------------------------------ #
    def color_por_distancia(self, d: float | None):
        if d is None:
            return dibujo.AZUL
        if d < self.cfg.distancia_cerca_m:
            return dibujo.ROJO
        if d < self.cfg.distancia_media_m:
            return dibujo.AMARILLO
        return dibujo.VERDE


def resaltar(img: np.ndarray, vehiculos: list[Vehiculo], detector: DetectorVehiculos,
             atenuar_fondo: bool = True) -> np.ndarray:
    """Modo 'atención': fondo en gris oscurecido, vehículos a todo color con
    contorno grueso del color de su distancia y etiqueta con los metros."""
    salida = img.copy()
    if atenuar_fondo:
        gris = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        salida = (gris * 0.45).astype(np.uint8)
        for v in vehiculos:
            if v.mascara is not None:
                salida[v.mascara] = img[v.mascara]
            else:
                x1, y1, x2, y2 = map(int, v.caja)
                salida[y1:y2, x1:x2] = img[y1:y2, x1:x2]

    grosor = max(3, img.shape[1] // 250)
    for v in sorted(vehiculos, key=lambda v: -(v.distancia_m or 0)):  # los cercanos encima
        color = dibujo.ROJO if v.se_acerca else detector.color_por_distancia(v.distancia_m)
        if v.mascara is not None:
            contornos, _ = cv2.findContours(v.mascara.astype(np.uint8), cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(salida, contornos, -1, color, grosor)
        else:
            dibujo.caja(salida, v.caja, color, grosor)
        etiqueta = v.nombre
        if v.distancia_m is not None:
            etiqueta += f" · {v.distancia_m:.0f} m"
        if v.se_acerca:
            etiqueta += " · ¡SE ACERCA!"
        color_txt = (0, 0, 0) if color == dibujo.AMARILLO else dibujo.BLANCO
        salida = dibujo.texto(salida, etiqueta, (v.caja[0], v.caja[1] - 26), color=color_txt, fondo=color)
    return salida
