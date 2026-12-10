"""Prueba del detector de líneas con carreteras sintéticas (no necesita GPU)."""
import cv2
import numpy as np
import pytest

from asistente.vision.lineas import detectar_lineas


def carretera(izq: str, der: str, w=1280, h=720, amarilla_der=False, ruido=False):
    rng = np.random.default_rng(0)
    img = np.full((h, w, 3), 70, np.uint8)
    yv = int(h * 0.55)
    img[:yv] = (200, 170, 120)

    def linea(xb, xt, tipo, color):
        n = 40
        for i in range(n):
            if tipo == "discontinua" and i % 4 >= 2:
                continue
            t0, t1 = i / n, (i + 1) / n
            p0 = (int(xb + t0 * (xt - xb)), int(h - t0 * (h - yv)))
            p1 = (int(xb + t1 * (xt - xb)), int(h - t1 * (h - yv)))
            cv2.line(img, p0, p1, color, max(2, int(14 * (1 - t0))))

    linea(int(w * 0.15), int(w * 0.47), izq, (255, 255, 255))
    linea(int(w * 0.85), int(w * 0.53), der, (0, 210, 230) if amarilla_der else (255, 255, 255))
    if ruido:
        img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    return img


@pytest.mark.parametrize("izq,der", [("continua", "discontinua"), ("discontinua", "continua"),
                                     ("continua", "continua"), ("discontinua", "discontinua")])
@pytest.mark.parametrize("ruido", [False, True])
def test_tipos(izq, der, ruido):
    lineas = {l.lado: l for l in detectar_lineas(carretera(izq, der, ruido=ruido))}
    assert lineas["izquierda"].tipo == izq
    assert lineas["derecha"].tipo == der


def test_color_amarillo():
    lineas = {l.lado: l for l in detectar_lineas(carretera("continua", "continua", amarilla_der=True))}
    assert lineas["derecha"].color == "amarilla"
    assert lineas["izquierda"].color == "blanca"


def test_sin_lineas():
    assert detectar_lineas(np.full((720, 1280, 3), 70, np.uint8)) == []


def foto_desde_dentro(izq: str, der: str, w=1280, h=720):
    """Carretera vista a través del parabrisas: el 30 % inferior es salpicadero,
    con un reflejo blanco diagonal (como el borde del volante al sol)."""
    img = carretera(izq, der, w, h)
    y_salp = int(h * 0.70)
    img[y_salp:] = (35, 35, 35)
    cv2.line(img, (int(w * 0.30), h - 10), (int(w * 0.42), y_salp + 10), (255, 255, 255), 12)
    calzada = np.zeros((h, w), bool)
    calzada[int(h * 0.55):y_salp] = True
    return img, calzada


@pytest.mark.parametrize("izq,der", [("continua", "discontinua"), ("discontinua", "continua")])
def test_salpicadero_con_mascara_de_calzada(izq, der):
    img, calzada = foto_desde_dentro(izq, der)
    lineas = {l.lado: l for l in detectar_lineas(img, calzada)}
    assert lineas["izquierda"].tipo == izq
    assert lineas["derecha"].tipo == der
    # la línea dibujada no baja al salpicadero
    assert lineas["izquierda"].p_inf[1] < int(720 * 0.70) + 15


def test_sin_calzada_no_hay_lineas():
    img, _ = foto_desde_dentro("continua", "continua")
    assert detectar_lineas(img, np.zeros(img.shape[:2], bool)) == []


def test_segmentos_mezclados_no_dan_una_linea_al_reves():
    """Trocitos con pendiente de 'derecha' repartidos de forma que el ajuste sale
    inclinado hacia la izquierda (pasaba con bordes de coches): se descartan."""
    w, h = 1280, 720
    img = np.full((h, w, 3), 70, np.uint8)
    img[: int(h * 0.55)] = (200, 170, 120)
    for (x0, y0) in [(700, 690), (850, 600), (1000, 510)]:
        # cada trocito baja hacia la derecha, pero la nube de trocitos sube hacia la derecha
        cv2.line(img, (x0, y0 - 40), (x0 + 30, y0), (255, 255, 255), 6)
    assert all(l.lado != "derecha" for l in detectar_lineas(img))
