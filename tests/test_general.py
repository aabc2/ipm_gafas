"""F3: mosaico para contar (sin modelos)."""
import numpy as np

from asistente.vision.general import fusionar, quitar_cortadas, trozos


def test_trozos_cubren_la_imagen_y_se_solapan():
    t = trozos((1000, 600), 2)
    assert len(t) == 4
    assert min(x0 for x0, *_ in t) == 0 and max(x1 for *_, x1, _ in t) == 1000
    assert t[0][2] > t[2][0]                  # el trozo de la izquierda pasa del centro


def test_quitar_las_cajas_cortadas_por_un_borde_interior():
    cajas = np.array([[10, 10, 50, 50], [450, 10, 599, 50]], float)   # la 2.ª toca el borde derecho del trozo
    c, s = quitar_cortadas(cajas, np.array([0.9, 0.8]), (0, 0, 600, 400), (1000, 600))
    assert len(c) == 1 and c[0][0] == 10


def test_borde_de_la_imagen_no_corta():
    cajas = np.array([[0, 10, 50, 50]], float)                          # toca el borde real de la imagen
    c, _ = quitar_cortadas(cajas, np.array([0.9]), (0, 0, 600, 400), (1000, 600))
    assert len(c) == 1


def test_fusionar_une_la_misma_persona_vista_dos_veces():
    cajas = np.array([[100, 100, 200, 300], [105, 110, 195, 290], [400, 100, 500, 300]], float)
    c, s = fusionar(cajas, np.array([0.5, 0.8, 0.7]))
    assert len(c) == 2 and 0.8 in s
