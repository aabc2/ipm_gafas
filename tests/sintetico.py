"""Vídeos sintéticos de "cabeza que se mueve" para los tests (sin cámara ni modelos).

Se genera un "mundo" con textura aleatoria y la cámara (640x480) es una
ventana que se mueve por él: si la cabeza baja X grados, la ventana baja
f·tan(X) píxeles y el contenido de la imagen sube.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from asistente.config import Config

W, H, FPS = 640, 480, 30
CFG = Config(device="cpu")
FOCAL = (W / 2) / math.tan(math.radians(CFG.fov_horizontal_grados) / 2)
MARGEN = 300


def _mundo() -> np.ndarray:
    rng = np.random.default_rng(0)
    ruido = rng.random((H + MARGEN, W)).astype(np.float32)
    gris = cv2.GaussianBlur(ruido, (0, 0), 2.5)
    gris = cv2.normalize(gris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)


MUNDO = _mundo()


def px(grados: float) -> int:
    return int(round(FOCAL * math.tan(math.radians(grados))))


def cabezada(t0: float, grados: float = 25.0, bajada: float = 0.3, abajo: float = 1.2, subida: float = 0.5):
    """Ángulo (grados hacia abajo) en función del tiempo para una cabezada que empieza en t0."""
    def f(t):
        if t < t0:
            return 0.0
        if t < t0 + bajada:
            return grados * (t - t0) / bajada
        if t < t0 + bajada + abajo:
            return grados
        if t < t0 + bajada + abajo + subida:
            return grados * (1 - (t - t0 - bajada - abajo) / subida)
        return 0.0
    return f


def frames(angulo_en, duracion: float):
    """Genera (t, frame) a FPS fotogramas por segundo."""
    for i in range(int(duracion * FPS)):
        t = i / FPS
        y = px(angulo_en(t))
        yield t, MUNDO[y:y + H]


def escribir_video(ruta: Path, angulo_en, duracion: float) -> Path:
    """Guarda el vídeo sintético (MJPG: poca pérdida, lo lee cualquier OpenCV)."""
    ruta = Path(ruta).with_suffix(".avi")
    escritor = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _, frame in frames(angulo_en, duracion):
        escritor.write(np.ascontiguousarray(frame))
    escritor.release()
    return ruta
