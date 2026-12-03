"""Detector de cabezadas con vídeos sintéticos (no necesita GPU ni modelos).

Se genera un "mundo" con textura aleatoria y la cámara (640x480) es una
ventana que se mueve por él: si la cabeza baja X grados, la ventana baja
f·tan(X) píxeles y el contenido de la imagen sube.
"""
import math

import cv2
import numpy as np

from asistente.config import Config
from asistente.vision.somnolencia import AVISO_CABEZADA, AVISO_REPETIDO, MonitorSomnolencia

W, H, FPS = 640, 480, 30
CFG = Config(device="cpu")
FOCAL = (W / 2) / math.tan(math.radians(CFG.fov_horizontal_grados) / 2)
MARGEN = 300


def _mundo():
    rng = np.random.default_rng(0)
    ruido = rng.random((H + MARGEN, W)).astype(np.float32)
    gris = cv2.GaussianBlur(ruido, (0, 0), 2.5)
    gris = cv2.normalize(gris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)


MUNDO = _mundo()


def _px(grados: float) -> int:
    return int(round(FOCAL * math.tan(math.radians(grados))))


def _simular(angulo_en, duracion: float):
    """angulo_en(t) -> grados hacia abajo. Devuelve (monitor, alertas)."""
    m = MonitorSomnolencia(CFG)
    alertas = []
    for i in range(int(duracion * FPS)):
        t = i / FPS
        y = _px(angulo_en(t))
        estado = m.actualizar(MUNDO[y:y + H], t)
        if estado.alerta:
            alertas.append((t, estado.alerta))
    return m, alertas


def _cabezada(t0: float, grados: float = 25.0, bajada: float = 0.3, abajo: float = 1.2, subida: float = 0.5):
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


def test_cabezada_detectada():
    m, alertas = _simular(_cabezada(3.0), 7.0)
    assert len(m.cabezadas) == 1
    assert 3.0 <= m.cabezadas[0] <= 3.6
    assert alertas[0][1] == AVISO_CABEZADA


def test_dos_cabezadas_aviso_fuerte():
    c1, c2 = _cabezada(2.0), _cabezada(6.0)
    m, alertas = _simular(lambda t: c1(t) + c2(t), 10.0)
    assert len(m.cabezadas) == 2
    assert alertas[-1][1] == AVISO_REPETIDO


def test_quieto_con_temblor_no_avisa():
    m, alertas = _simular(lambda t: 2.0 + 1.5 * math.sin(2 * math.pi * 1.5 * t), 6.0)
    assert m.cabezadas == [] and alertas == []


def test_bajada_lenta_no_es_cabezada():
    # Una cuesta o mirar abajo poco a poco: 15 grados en 8 segundos
    m, alertas = _simular(lambda t: min(15.0, 15.0 * t / 8.0), 10.0)
    assert m.cabezadas == [] and alertas == []


def test_cabezada_pequena_no_avisa():
    m, _ = _simular(_cabezada(2.0, grados=8.0), 5.0)
    assert m.cabezadas == []
