import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
from asistente.vision.senales import color_semaforo  # noqa: E402


@pytest.mark.parametrize("encendida,bgr", [(0, (40, 40, 255)), (1, (0, 190, 255)), (2, (90, 255, 60))])
def test_color_semaforo(encendida, bgr):
    img = np.full((200, 100, 3), 30, np.uint8)
    for i in range(3):
        color = bgr if i == encendida else (50, 50, 50)
        cv2.circle(img, (50, 35 + i * 65), 22, color, -1)
    assert color_semaforo(img, (0, 0, 100, 200)) == ["rojo", "ambar", "verde"][encendida]


def test_semaforo_apagado():
    img = np.full((200, 100, 3), 30, np.uint8)
    assert color_semaforo(img, (0, 0, 100, 200)) is None


def test_carcasa_amarilla_apagada_no_es_ambar():
    img = np.full((200, 100, 3), 30, np.uint8)
    img[20:180, 20:80] = (30, 160, 175)        # pintura amarilla mate (V≈175), sin luz encendida
    assert color_semaforo(img, (0, 0, 100, 200)) is None
