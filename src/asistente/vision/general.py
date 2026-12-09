"""Funcionalidad 3: cualquier objeto y cualquier escena (generalización).

El enunciado pide que el asistente no se quede en un dominio: tiene que
funcionar también con una foto de una cocina, un parque o una tienda.

- BUSCAR / CONTAR: YOLO-World (vocabulario abierto) con el objeto que dice el
  usuario, traducido al inglés. Es el mismo modelo que ya usamos para las
  señales, así que no hace falta otro detector.
- DESCRIBIR: BLIP genera una descripción en inglés y MarianMT la traduce.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from ..config import CONFIG, Config
from . import dibujo


@dataclass
class Deteccion:
    etiqueta: str                                  # lo que dijo el usuario ("papelera")
    confianza: float
    caja: tuple[float, float, float, float]

    def lado(self, ancho_img: int) -> str:
        cx = (self.caja[0] + self.caja[2]) / 2
        if cx < ancho_img / 3:
            return "a la izquierda"
        if cx > 2 * ancho_img / 3:
            return "a la derecha"
        return "en el centro"


class DetectorGeneral:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        self._clases_actuales: tuple[str, ...] | None = None

    @cached_property
    def yolo_world(self):
        # Instancia propia: la de señales tiene fijadas sus clases ("traffic sign").
        from ultralytics import YOLO

        return YOLO(self.cfg.yolo_world_modelo)

    @cached_property
    def captioner(self):
        from ..herramientas import preparar_transformers
        preparar_transformers()
        from transformers import BlipForConditionalGeneration, BlipProcessor

        proc = BlipProcessor.from_pretrained(self.cfg.caption_modelo)
        modelo = BlipForConditionalGeneration.from_pretrained(self.cfg.caption_modelo).to(self.cfg.device).eval()
        return proc, modelo

    # ------------------------------------------------------------------ #
    def buscar(self, img: np.ndarray, objeto_es: str, objeto_en: str) -> list[Deteccion]:
        """Detecta `objeto_en` (texto en inglés) y devuelve las cajas ordenadas por confianza."""
        clases = (objeto_en,)
        if clases != self._clases_actuales:        # set_classes recalcula el texto con CLIP
            self.yolo_world.set_classes(list(clases))
            self._clases_actuales = clases
        r = self.yolo_world.predict(img, conf=self.cfg.conf_general, imgsz=self.cfg.imgsz_general,
                                    device=self.cfg.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        dets = [Deteccion(objeto_es, float(c), tuple(map(float, b)))
                for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        return sorted(dets, key=lambda d: -d.confianza)

    def describir(self, img: np.ndarray) -> str:
        """Descripción corta de la escena, en inglés."""
        import torch
        from PIL import Image

        proc, modelo = self.captioner
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            entrada = proc(images=pil, return_tensors="pt").to(self.cfg.device)
            # Búsqueda por haces: con la voraz (1 haz) BLIP a veces se inventa frases
            # raras ("person and person are the only players in the world").
            salida = modelo.generate(**entrada, max_new_tokens=40, num_beams=3, repetition_penalty=1.3)
        return proc.decode(salida[0], skip_special_tokens=True).strip()


def dibujar_detecciones(img: np.ndarray, dets: list[Deteccion]) -> np.ndarray:
    salida = img.copy()
    grosor = max(3, img.shape[1] // 300)
    for d in dets:
        dibujo.caja(salida, d.caja, dibujo.MORADO, grosor)
    for d in dets:
        salida = dibujo.texto(salida, f"{d.etiqueta} ({d.confianza:.0%})", (d.caja[0], d.caja[1] - 26),
                              fondo=dibujo.MORADO)
    return salida
