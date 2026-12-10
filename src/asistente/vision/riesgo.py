"""Funcionalidad 2 (parte visual): riesgo de colisión a partir de la GEOMETRÍA 3D.

La F1 lee normas (qué dice una señal, cómo es una línea); esta funcionalidad
mide el espacio: cuánto falta para chocar con lo que hay delante.

1. PROFUNDIDAD: Depth Anything V2 (métrico, exteriores) estima los metros de
   cada píxel de la imagen.
2. OBSTÁCULOS SIN CLASE: el suelo se aleja al subir en la imagen y, para una
   cámara a una altura H con focal f, su profundidad D cambia por fila como
   |dD/dy| ≈ D² / (H·f). Un obstáculo (coche, caja, muro, persona) es una
   superficie vertical: tiene casi la misma profundidad en toda su altura, así
   que su |dD/dy| es mucho menor. Se buscan esas zonas dentro del PASILLO por el
   que va a pasar el coche, sin necesidad de saber qué son.
3. NOMBRE: si un obstáculo coincide con un objeto de YOLO (coche, peatón...),
   se le pone su nombre; si no, es «un obstáculo».
4. TIEMPO HASTA EL CHOQUE (vídeo): con la distancia de cada frame se calcula la
   velocidad a la que se acerca y TTC = distancia / velocidad.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from ..config import CONFIG, Config
from . import dibujo
from ..conocimiento.razonamiento import decimal


@dataclass
class Obstaculo:
    mascara: np.ndarray                    # bool (H, W)
    distancia_m: float
    caja: tuple[int, int, int, int]
    nombre: str = "un obstáculo"


def limite_inferior(y_capo: float | None) -> float:
    """Hasta dónde baja el pasillo: con capó o salpicadero se deja margen, porque
    su borde tiene la profundidad de algo vertical a 3 m y parecería un obstáculo."""
    return min(0.95, y_capo - 0.07) if y_capo else 0.95


def pasillo(h: int, w: int, y_inf: float = 0.95) -> np.ndarray:
    """Trapecio por el que va a pasar el coche: ancho abajo, estrecho hacia el horizonte."""
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [_poligono(h, w, y_inf)], 1)
    return m > 0


def _poligono(h: int, w: int, y_inf: float = 0.95) -> np.ndarray:
    return np.array([(int(w * 0.28), int(h * y_inf)), (int(w * 0.72), int(h * y_inf)),
                     (int(w * 0.53), int(h * 0.45)), (int(w * 0.47), int(h * 0.45))], np.int32)


class AnalizadorRiesgo:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg

    @cached_property
    def depth(self):
        from ..herramientas import preparar_transformers
        preparar_transformers()
        from transformers import pipeline

        return pipeline("depth-estimation", model=self.cfg.depth_modelo,
                        device=0 if self.cfg.device == "cuda" else -1)

    def profundidad(self, img: np.ndarray) -> np.ndarray:
        """Mapa de profundidad en metros, del tamaño de la imagen."""
        from PIL import Image

        out = self.depth(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        prof = out["predicted_depth"].squeeze().cpu().numpy().astype(np.float32)
        return cv2.resize(prof, (img.shape[1], img.shape[0]))

    def focal_px(self, ancho: int) -> float:
        return (ancho / 2) / math.tan(math.radians(self.cfg.fov_horizontal_grados) / 2)

    def superficies_verticales(self, prof: np.ndarray) -> np.ndarray:
        """True donde la profundidad casi no cambia con la fila (no es suelo)."""
        h, w = prof.shape
        suave = cv2.GaussianBlur(prof, (0, 0), max(1.0, h / 150))
        grad = np.abs(np.gradient(suave, axis=0)) + 1e-6
        suelo = suave ** 2 / (self.cfg.altura_camara_m * self.focal_px(w))
        return (grad / suelo) < self.cfg.ratio_vertical

    def obstaculos(self, prof: np.ndarray, y_capo: float | None = None) -> list[Obstaculo]:
        """Obstáculos dentro del pasillo y a menos de `distancia_media_m`, del más cercano al más lejano."""
        h, w = prof.shape
        y_inf = limite_inferior(y_capo)
        zona = pasillo(h, w, y_inf) & self.superficies_verticales(prof) & (prof < self.cfg.distancia_media_m)
        zona = cv2.morphologyEx(zona.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(zona)
        min_area = self.cfg.area_min_obstaculo * h * w
        res = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < min_area:
                continue
            m = etiquetas == i
            res.append(Obstaculo(m, float(np.percentile(prof[m], 10)), (int(x), int(y), int(x + bw), int(y + bh))))
        return sorted(res, key=lambda o: o.distancia_m)


PLURAL = {"peatón": "personas", "coche": "coches", "moto": "motos", "bicicleta": "bicicletas",
          "camión": "camiones", "autobús": "autobuses"}
_ARTICULO = {"peatón": "un", "coche": "un", "camión": "un", "autobús": "un", "moto": "una", "bicicleta": "una"}


def nombrar(obstaculos: list[Obstaculo], vehiculos) -> None:
    """Pone a cada obstáculo el nombre de la clase de YOLO que más lo cubre
    («un coche»; «varias personas» si son varios objetos de esa clase)."""
    for o in obstaculos:
        area = max(1, np.count_nonzero(o.mascara))
        por_clase: dict[str, tuple[float, int]] = {}
        for v in vehiculos:
            if v.mascara is None:
                continue
            s = np.count_nonzero(o.mascara & v.mascara) / area
            if s > 0.02:
                tot, n = por_clase.get(v.nombre, (0.0, 0))
                por_clase[v.nombre] = (tot + s, n + 1)
        if not por_clase:
            continue
        nombre, (cubierto, n) = max(por_clase.items(), key=lambda kv: kv[1][0])
        if cubierto < 0.2:
            continue
        o.nombre = f"varias {PLURAL[nombre]}" if n > 1 and nombre == "peatón" else (
            f"varios {PLURAL[nombre]}" if n > 1 else f"{_ARTICULO.get(nombre, 'un')} {nombre}")


class SeguidorTTC:
    """Tiempo hasta el choque en vídeo a partir de la distancia al obstáculo del pasillo."""

    def __init__(self, ventana_s: float = 1.2, min_s: float = 0.6, max_salto: float = 0.35):
        self.hist: deque = deque()
        self.ventana_s, self.min_s, self.max_salto = ventana_s, min_s, max_salto

    def actualizar(self, t: float, distancia: float | None) -> tuple[float, float | None]:
        """Devuelve (velocidad de acercamiento en m/s, TTC en s o None)."""
        if distancia is None:
            self.hist.clear()
            return 0.0, None
        if self.hist and abs(distancia - self.hist[-1][1]) > self.max_salto * self.hist[-1][1]:
            self.hist.clear()                         # salto brusco: es otro obstáculo
        self.hist.append((t, distancia))
        while self.hist and t - self.hist[0][0] > self.ventana_s:
            self.hist.popleft()
        if len(self.hist) < 4 or t - self.hist[0][0] < self.min_s:
            return 0.0, None
        ts, ds = np.array(self.hist).T
        v = -float(np.polyfit(ts, ds, 1)[0])          # pendiente negativa = se acerca
        return v, (distancia / v if v > 0.5 else None)


def mapa_profundidad(img: np.ndarray, prof: np.ndarray, obstaculos: list[Obstaculo],
                     max_m: float = 40.0, y_inf: float = 0.95, ttc: float | None = None) -> np.ndarray:
    """Imagen con la profundidad en color (rojo = cerca, azul = lejos), el pasillo
    y el obstáculo más cercano marcado con sus metros."""
    cerca = 255 - np.clip(prof / max_m * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(cerca, cv2.COLORMAP_TURBO)
    salida = cv2.addWeighted(img, 0.45, color, 0.55, 0)
    h, w = img.shape[:2]
    grosor = max(2, w // 400)
    cv2.polylines(salida, [_poligono(h, w, y_inf)], True, dibujo.BLANCO, grosor)
    for k, o in enumerate(obstaculos[:3]):
        contornos, _ = cv2.findContours(o.mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = dibujo.ROJO if k == 0 else dibujo.AMARILLO
        cv2.drawContours(salida, contornos, -1, col, grosor + 1)
        etiqueta = f"{o.nombre.split(' ', 1)[-1]} · {o.distancia_m:.0f} m"
        if k == 0 and ttc is not None:
            etiqueta += f" · choque en {decimal(ttc)} s"
        color_txt = (0, 0, 0) if col == dibujo.AMARILLO else dibujo.BLANCO
        salida = dibujo.texto(salida, etiqueta, (o.caja[0], o.caja[1] - 30), color=color_txt, fondo=col)
    return salida
