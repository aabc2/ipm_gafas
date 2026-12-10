"""Funcionalidad 1 (plus): líneas continuas vs discontinuas con visión clásica.

Pasos:
 1. Región de interés (ROI): trapecio en la parte baja de la imagen (la calzada).
 2. Máscara de pintura: blanco (poca saturación, mucho brillo) o amarillo (HSV).
 3. Bordes de Canny + transformada de Hough probabilística -> segmentos.
 4. Se separan en línea izquierda (pendiente negativa) y derecha (positiva) y
    se ajusta una recta x = a*y + b por cada lado.
 5. Se recorre la recta de abajo arriba y se mide qué fracción está pintada
    y en cuántos trozos: casi todo pintado = continua; trozos con huecos = discontinua.

Si se pasa una máscara de la CALZADA (segmentación semántica, ver
vision/carretera.py), la ROI deja de ser un trapecio fijo y pasa a ser la
calzada real: así no se confunden con líneas el salpicadero, el volante, las
manos o los reflejos del sol, que aparecen en las fotos tomadas desde dentro.

En España se circula por la derecha, así que para adelantar o cambiar al carril
izquierdo importa la línea de la IZQUIERDA.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import dibujo

# Parámetros de la ROI (fracciones del tamaño de la imagen). Ajustar según la cámara.
ROI_Y_SUP = 0.60    # dónde empieza la calzada (aprox. por debajo del horizonte)
ROI_Y_INF = 0.95    # se descarta el capó
ROI_X_SUP = (0.38, 0.62)


@dataclass
class Linea:
    lado: str                       # "izquierda" / "derecha"
    tipo: str                       # "continua" / "discontinua" / "desconocida"
    color: str                      # "blanca" / "amarilla"
    relleno: float                  # fracción pintada a lo largo de la recta
    n_segmentos: int
    p_inf: tuple[int, int]          # punto inferior (x, y)
    p_sup: tuple[int, int]          # punto superior (x, y)

    @property
    def se_puede_cruzar(self) -> bool | None:
        return {"continua": False, "discontinua": True}.get(self.tipo)


def _mascaras(img: np.ndarray, roi: np.ndarray):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blanco = cv2.inRange(hsv, (0, 0, 170), (180, 60, 255))
    amarillo = cv2.inRange(hsv, (15, 80, 120), (35, 255, 255))
    blanco = cv2.bitwise_and(blanco, roi)
    amarillo = cv2.bitwise_and(amarillo, roi)
    pintura = cv2.morphologyEx(cv2.bitwise_or(blanco, amarillo), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return pintura, blanco, amarillo


def _roi(h: int, w: int) -> np.ndarray:
    roi = np.zeros((h, w), np.uint8)
    poly = np.array([[(0, int(h * ROI_Y_INF)), (w, int(h * ROI_Y_INF)),
                      (int(w * ROI_X_SUP[1]), int(h * ROI_Y_SUP)),
                      (int(w * ROI_X_SUP[0]), int(h * ROI_Y_SUP))]], np.int32)
    cv2.fillPoly(roi, poly, 255)
    return roi


def detectar_lineas(img: np.ndarray, mascara_carretera: np.ndarray | None = None) -> list[Linea]:
    """mascara_carretera: bool/uint8 (H, W), True donde hay calzada. Opcional."""
    h, w = img.shape[:2]
    calzada = None
    if mascara_carretera is not None:
        calzada = (mascara_carretera > 0).astype(np.uint8) * 255
        if calzada.sum() < 0.01 * 255 * h * w:      # casi no se ve carretera
            return []
        # se dilata un poco: la pintura del borde a veces queda fuera de "road"
        calzada = cv2.dilate(calzada, np.ones((15, 15), np.uint8))
        roi = calzada
        filas = np.where(calzada.any(axis=1))[0]
        y_top, y_bot = int(filas.min()), int(filas.max())
        # cerca del punto de fuga las líneas se juntan: se ignora el 15 % superior
        y_inf, y_sup = y_bot, int(y_top + 0.15 * (y_bot - y_top))
    else:
        roi = _roi(h, w)
        y_inf, y_sup = int(h * ROI_Y_INF) - 1, int(h * ROI_Y_SUP)

    pintura, blanco, amarillo = _mascaras(img, roi)
    bordes = cv2.Canny(pintura, 50, 150)
    segs = cv2.HoughLinesP(bordes, 1, np.pi / 180, threshold=15,
                           minLineLength=max(10, h // 60), maxLineGap=max(5, h // 120))
    if segs is None:
        return []

    lados: dict[str, list] = {"izquierda": [], "derecha": []}
    # reshape: la forma de la salida varía entre versiones de OpenCV
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(int).tolist():
        if x2 == x1:
            continue
        pendiente = (y2 - y1) / (x2 - x1)
        if abs(pendiente) < 0.3:            # casi horizontal: pasos de cebra, sombras...
            continue
        xm = (x1 + x2) / 2
        if pendiente < 0 and xm < w * 0.55:
            lados["izquierda"].append((x1, y1, x2, y2))
        elif pendiente > 0 and xm > w * 0.45:
            lados["derecha"].append((x1, y1, x2, y2))

    lineas = []
    for lado, s in lados.items():
        if not s:
            continue
        # Ajuste x = a*y + b ponderado por la longitud de cada segmento
        ys = np.array([[a[1], a[3]] for a in s], float).ravel()
        xs = np.array([[a[0], a[2]] for a in s], float).ravel()
        pesos = np.repeat([np.hypot(a[2] - a[0], a[3] - a[1]) for a in s], 2)
        a, b = np.polyfit(ys, xs, 1, w=pesos)
        # La recta ajustada debe inclinarse hacia el lado correcto (izquierda:
        # x crece al subir -> a < 0; derecha: a > 0). Si no, los segmentos eran
        # ruido mezclado (bordes de coches, sombras) y no una línea de verdad.
        if (lado == "izquierda" and a >= 0) or (lado == "derecha" and a <= 0):
            continue
        lineas.append(_clasificar(lado, a, b, y_inf, y_sup, pintura, blanco, amarillo, w, calzada))
    return lineas


def _clasificar(lado, a, b, y_inf, y_sup, pintura, blanco, amarillo, w, calzada=None) -> Linea:
    ys = np.arange(y_inf, y_sup, -1)
    xs = (a * ys + b).astype(int)
    dentro = (xs >= 0) & (xs < w)
    ys, xs = ys[dentro], xs[dentro]
    if calzada is not None:
        # solo se mide la recta donde pasa por la calzada (no por el salpicadero
        # ni por un coche que la tapa): si no, los huecos falsearían el tipo
        en_calzada = calzada[ys, xs] > 0
        ys, xs = ys[en_calzada], xs[en_calzada]
    if len(ys) < 10:
        return Linea(lado, "desconocida", "blanca", 0.0, 0, (0, 0), (0, 0))

    r = max(3, w // 150)                     # tolerancia lateral en píxeles
    pintado = np.array([pintura[y, max(0, x - r):x + r + 1].any() for x, y in zip(xs, ys)])
    n_amarillo = sum(amarillo[y, max(0, x - r):x + r + 1].any() for x, y in zip(xs, ys))
    n_blanco = sum(blanco[y, max(0, x - r):x + r + 1].any() for x, y in zip(xs, ys))

    relleno = float(pintado.mean())
    # Trozos pintados (ignorando huecos/trozos muy cortos, que son ruido)
    min_len = max(3, len(pintado) // 40)
    trozos = _trozos(pintado, min_len)

    if relleno >= 0.80:
        tipo = "continua"
    elif len(trozos) >= 2 and relleno >= 0.12:
        tipo = "discontinua"
    elif len(trozos) == 1 and relleno >= 0.65:
        tipo = "continua"        # algo tapada (p. ej. por un coche)
    else:
        tipo = "desconocida"

    return Linea(lado, tipo, "amarilla" if n_amarillo > n_blanco else "blanca", relleno,
                 len(trozos), (int(xs[0]), int(ys[0])), (int(xs[-1]), int(ys[-1])))


def _trozos(v: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Tramos consecutivos de True con longitud >= min_len (rellenando huecos minúsculos)."""
    v = v.copy()
    # cerrar huecos de 1-2 muestras (pintura gastada)
    for i in range(1, len(v) - 2):
        if not v[i] and v[i - 1] and (v[i + 1] or v[i + 2]):
            v[i] = True
    trozos, inicio = [], None
    for i, x in enumerate(np.append(v, False)):
        if x and inicio is None:
            inicio = i
        elif not x and inicio is not None:
            if i - inicio >= min_len:
                trozos.append((inicio, i))
            inicio = None
    return trozos


class SuavizadorLineas:
    """Para vídeo: voto por mayoría de los últimos N frames por cada lado.
    Una discontinua 'parpadea' entre frames; esto evita respuestas inestables."""

    def __init__(self, n: int = 8):
        self.hist = {"izquierda": deque(maxlen=n), "derecha": deque(maxlen=n)}

    def actualizar(self, lineas: list[Linea]) -> list[Linea]:
        for l in lineas:
            if l.tipo != "desconocida":
                self.hist[l.lado].append(l.tipo)
        for l in lineas:
            if self.hist[l.lado]:
                l.tipo = Counter(self.hist[l.lado]).most_common(1)[0][0]
        return lineas

    def tipo(self, lado: str) -> str:
        h = self.hist[lado]
        return Counter(h).most_common(1)[0][0] if h else "desconocida"


def dibujar_lineas(img: np.ndarray, lineas: list[Linea]) -> np.ndarray:
    """Rojo = no se puede cruzar (continua); verde = se puede (discontinua)."""
    salida = img.copy()
    grosor = max(4, img.shape[1] // 150)
    for l in lineas:
        color = {True: dibujo.VERDE, False: dibujo.ROJO}.get(l.se_puede_cruzar, dibujo.AMARILLO)
        cv2.line(salida, l.p_inf, l.p_sup, color, grosor, cv2.LINE_AA)
        x = l.p_sup[0] - 120 if l.lado == "izquierda" else l.p_sup[0] + 10
        salida = dibujo.texto(salida, f"{l.tipo}", (max(0, x), l.p_sup[1] - 30), fondo=color)
    return salida
