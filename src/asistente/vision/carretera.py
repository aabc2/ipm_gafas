"""Segmentación semántica de la calzada con SegFormer (entrenado en Cityscapes).

Sirve para que el detector de líneas busque pintura SOLO sobre la carretera.
En las fotos tomadas desde dentro del coche (como las de unas gafas), la parte
de abajo de la imagen es el salpicadero, el volante y las manos: sin esta
máscara, un reflejo o el borde del volante se tomaban por una línea.

Cityscapes tiene 19 clases; la 0 es "road" (calzada, con sus marcas viales).
Es segmentación semántica: una clase por PÍXEL, no cajas como YOLO.
"""
from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np

from ..config import CONFIG, Config

CLASE_CALZADA = 0


class SegmentadorCarretera:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        self._fallo = False      # si el modelo no carga, no se reintenta en cada imagen

    @cached_property
    def _modelo(self):
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        proc = AutoImageProcessor.from_pretrained(self.cfg.segformer_modelo)
        modelo = SegformerForSemanticSegmentation.from_pretrained(self.cfg.segformer_modelo)
        return proc, modelo.to(self.cfg.device).eval()

    def mascara(self, img: np.ndarray) -> np.ndarray | None:
        """Devuelve una máscara bool (H, W) de la calzada, o None si falla el modelo."""
        import torch

        if self._fallo:
            return None
        try:
            proc, modelo = self._modelo
        except Exception as e:  # sin modelo: el detector usa la ROI fija de siempre
            print(f"[Carretera] No se pudo cargar SegFormer ({e}); uso la ROI fija.")
            self._fallo = True
            return None
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        entrada = proc(images=rgb, return_tensors="pt").to(self.cfg.device)
        with torch.no_grad():
            logits = modelo(**entrada).logits                     # (1, 19, H/4, W/4)
        logits = torch.nn.functional.interpolate(logits, size=img.shape[:2], mode="bilinear",
                                                 align_corners=False)
        return (logits.argmax(1)[0] == CLASE_CALZADA).cpu().numpy()
