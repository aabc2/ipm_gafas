import numpy as np

from asistente.vision import dibujo


def test_texto_no_se_sale_de_la_imagen():
    img = np.zeros((200, 300, 3), np.uint8)
    w, h = dibujo.medir(img, "Velocidad máxima 40 (91%)")
    x, y = dibujo.dentro(img, 280, 190, w, h)      # pedido casi fuera, abajo a la derecha
    assert x + w <= 300 and y + h <= 200 and x >= 0 and y >= 0
    out = dibujo.texto(img, "Velocidad máxima 40 (91%)", (280, 190))
    assert out.shape == img.shape and out.any()


def test_banner_multilinea():
    img = np.zeros((400, 600, 3), np.uint8)
    out = dibujo.banner(img, "La velocidad máxima es de 40 kilómetros por hora. " * 3)
    assert out[:150].any()
