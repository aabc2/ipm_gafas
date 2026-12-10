"""Funcionalidad 1 (plus): líneas continuas vs discontinuas con visión clásica.

Pasos:
 1. Región de interés (ROI): trapecio en la parte baja de la imagen (la calzada).
 2. Máscara de pintura: blanco (poca saturación, mucho brillo) o amarillo (HSV).
 3. Bordes de Canny + transformada de Hough probabilística -> segmentos.
 4. Se separan en línea izquierda (pendiente negativa) y derecha (positiva) y
    en cada lado se elige la recta con RANSAC: la que más segmentos explica y,
    entre las buenas, la más cercana al centro (la de nuestro carril). Así no
    se mezclan la línea central con la del borde de la calzada.
 5. Se recorre la recta de abajo arriba y se mide qué fracción está pintada
    y en cuántos trozos: casi todo pintado = continua; trozos con huecos = discontinua.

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
# Las líneas ocupan poco de la calzada (~3 %). Si más de esto parece pintura,
# es una superficie clara (acera al sol, nieve...) y no se buscan líneas.
MAX_PINTURA = 0.20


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


def _quitar_manchas(pintura: np.ndarray, *otras: np.ndarray, area_roi: int) -> None:
    """Borra las manchas grandes y nada alargadas (cielo, pared, acera al sol).

    Una línea pintada, aunque sea continua, es larga y estrecha: su rectángulo
    mínimo es al menos 4 veces más largo que ancho. Si el horizonte cae más bajo
    de lo previsto, el cielo entra en la zona de la calzada y sale como "pintura".
    """
    contornos, _ = cv2.findContours(pintura, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contornos:
        if cv2.contourArea(c) < 0.004 * area_roi:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if max(rw, rh) / max(1.0, min(rw, rh)) < 4:
            for m in (pintura, *otras):
                cv2.drawContours(m, [c], -1, 0, -1)


def _mejor_recta(s: list, w: int, y_ref: int) -> tuple[float, float, int]:
    """RANSAC sobre los segmentos de un lado: devuelve (a, b, y más alta) de x = a*y + b."""
    segs = np.array(s, float)
    largos = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    tol = max(4.0, w * 0.012)
    candidatos = []
    for x1, y1, x2, y2 in segs:
        a = (x2 - x1) / (y2 - y1)
        b = x1 - a * y1
        dentro = ((np.abs(segs[:, 0] - (a * segs[:, 1] + b)) < tol) &
                  (np.abs(segs[:, 2] - (a * segs[:, 3] + b)) < tol))
        candidatos.append((largos[dentro].sum(), a, b, dentro))
    mejor = max(c[0] for c in candidatos)
    buenas = [c for c in candidatos if c[0] >= 0.5 * mejor]
    _, a, b, dentro = min(buenas, key=lambda c: abs(c[1] * y_ref + c[2] - w / 2))
    elegidos = segs[dentro]
    ys = elegidos[:, [1, 3]].ravel()
    xs = elegidos[:, [0, 2]].ravel()
    a, b = np.polyfit(ys, xs, 1, w=np.repeat(largos[dentro], 2))
    return float(a), float(b), int(ys.min())


def _roi(h: int, w: int, y_inf: float = ROI_Y_INF) -> np.ndarray:
    roi = np.zeros((h, w), np.uint8)
    poly = np.array([[(0, int(h * y_inf)), (w, int(h * y_inf)),
                      (int(w * ROI_X_SUP[1]), int(h * ROI_Y_SUP)),
                      (int(w * ROI_X_SUP[0]), int(h * ROI_Y_SUP))]], np.int32)
    cv2.fillPoly(roi, poly, 255)
    return roi


def detectar_lineas(img: np.ndarray, y_inf: float | None = None,
                    calzada: np.ndarray | None = None) -> list[Linea]:
    """`y_inf`: hasta dónde llega la calzada (fracción de la altura). Por defecto
    ROI_Y_INF; en vídeo lo calcula DetectorCapo para no confundir el salpicadero.
    `calzada`: máscara bool (H, W) de la carretera segmentada con SegFormer
    (vision/carretera.py). Si se da, la pintura solo se busca sobre la calzada
    real y no sobre el salpicadero, el volante o un reflejo del sol."""
    h, w = img.shape[:2]
    y_inf = ROI_Y_INF if y_inf is None else min(y_inf, ROI_Y_INF)
    if y_inf - ROI_Y_SUP < 0.12:                # casi no queda calzada visible
        return []
    roi = _roi(h, w, y_inf)
    if calzada is not None:
        if np.count_nonzero(calzada) < 0.02 * h * w:     # casi no se ve carretera
            return []
        # se dilata: la pintura del borde a veces queda fuera de la clase "road"
        calzada = cv2.dilate(calzada.astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
        roi = cv2.bitwise_and(roi, calzada)
    pintura, blanco, amarillo = _mascaras(img, roi)
    if np.count_nonzero(pintura) > MAX_PINTURA * np.count_nonzero(roi):
        return []
    _quitar_manchas(pintura, blanco, amarillo, area_roi=np.count_nonzero(roi))
    bordes = cv2.Canny(pintura, 50, 150)
    segs = cv2.HoughLinesP(bordes, 1, np.pi / 180, threshold=15,
                           minLineLength=max(10, h // 60), maxLineGap=max(5, h // 120))
    if segs is None:
        return []

    lados: dict[str, list] = {"izquierda": [], "derecha": []}
    # reshape: la forma de la salida varía entre versiones de OpenCV
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(int).tolist():
        if x2 == x1 or y2 == y1:
            continue
        pendiente = (y2 - y1) / (x2 - x1)
        if abs(pendiente) < 0.3:            # casi horizontal: pasos de cebra, sombras...
            continue
        xm = (x1 + x2) / 2
        if pendiente < 0 and xm < w * 0.55:
            lados["izquierda"].append((x1, y1, x2, y2))
        elif pendiente > 0 and xm > w * 0.45:
            lados["derecha"].append((x1, y1, x2, y2))

    y_inf, y_sup = int(h * y_inf) - 1, int(h * ROI_Y_SUP)
    lineas = []
    for lado, s in lados.items():
        if not s:
            continue
        a, b, y_top = _mejor_recta(s, w, y_inf)
        # La recta tiene que inclinarse hacia su lado (izquierda: x crece al subir).
        # Si no, eran trozos sueltos (bordes de coches, sombras) y no una línea.
        if (lado == "izquierda" and a >= 0) or (lado == "derecha" and a <= 0):
            continue
        # Se mide solo hasta donde llega la línea (no se prolonga hacia el cielo)
        if (y_inf - max(y_top, y_sup)) < 0.25 * (y_inf - y_sup):
            continue                            # demasiado corta para decidir
        lineas.append(_clasificar(lado, a, b, y_inf, max(y_top, y_sup), pintura, blanco, amarillo, w, calzada))
    return lineas


def _clasificar(lado, a, b, y_inf, y_sup, pintura, blanco, amarillo, w, calzada=None) -> Linea:
    ys = np.arange(y_inf, y_sup, -1)
    xs = (a * ys + b).astype(int)
    dentro = (xs >= 0) & (xs < w)
    ys, xs = ys[dentro], xs[dentro]
    if calzada is not None:
        # solo se mide la recta donde pasa por la calzada (no por un coche que la tapa)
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


class DetectorCapo:
    """Para vídeo: encuentra el capó o el salpicadero que tapan la parte baja.

    La carretera cambia de un frame a otro y el salpicadero no. Se guardan los
    frames en miniatura y se busca, desde abajo, el bloque de filas casi
    quietas. Sin esto, el borde del salpicadero o el limpiaparabrisas pueden
    parecer una línea de la calzada.
    """

    def __init__(self, max_frames: int = 60, min_frames: int = 5):
        self.frames: deque = deque(maxlen=max_frames)
        self.min_frames = min_frames

    def actualizar(self, frame: np.ndarray) -> float | None:
        """Devuelve dónde empieza el capó (fracción de la altura) o None si aún no se sabe."""
        gris = cv2.cvtColor(cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.frames.append(gris.astype(np.float32))
        if len(self.frames) < self.min_frames:
            return None
        quieto = np.stack(self.frames).std(axis=0) < 6.0      # píxel que casi no cambia
        filas = quieto.mean(axis=1)                            # fracción de píxeles quietos por fila
        h = len(filas)
        y = h
        while y > h // 2 and filas[y - 1] > 0.6:               # subir mientras las filas estén quietas
            y -= 1
        return None if y == h else (y - 1) / h                 # una fila de margen


class SuavizadorLineas:
    """Para vídeo: voto por mayoría de los últimos N frames por cada lado.
    Una discontinua 'parpadea' entre frames; esto evita respuestas inestables.

    Para la respuesta final se mira TODO el vídeo y se exige fiabilidad: que la
    línea se haya clasificado en bastantes frames (`min_vista`) y que esos
    frames estén de acuerdo (`min_acuerdo`). Si no, el tipo es «desconocida» y
    el asistente dice que no la distingue bien en lugar de arriesgarse."""

    def __init__(self, n: int = 8, min_vista: float = 0.5, min_acuerdo: float = 0.75):
        self.hist = {"izquierda": deque(maxlen=n), "derecha": deque(maxlen=n)}
        self.votos = {"izquierda": Counter(), "derecha": Counter()}
        self.frames = 0
        self.min_vista, self.min_acuerdo = min_vista, min_acuerdo

    def actualizar(self, lineas: list[Linea]) -> list[Linea]:
        self.frames += 1
        for l in lineas:
            if l.tipo != "desconocida":
                self.hist[l.lado].append(l.tipo)
                self.votos[l.lado][l.tipo] += 1
        for l in lineas:
            if self.hist[l.lado]:
                l.tipo = Counter(self.hist[l.lado]).most_common(1)[0][0]
        return lineas

    def fiabilidad(self, lado: str) -> tuple[str, float, float]:
        """(tipo mayoritario, fracción de frames en que se clasificó, acuerdo entre ellos)."""
        votos = self.votos[lado]
        n = sum(votos.values())
        if not n:
            return "desconocida", 0.0, 0.0
        tipo, k = votos.most_common(1)[0]
        return tipo, n / max(self.frames, 1), k / n

    def tipo(self, lado: str) -> str:
        tipo, vista, acuerdo = self.fiabilidad(lado)
        return tipo if vista >= self.min_vista and acuerdo >= self.min_acuerdo else "desconocida"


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
