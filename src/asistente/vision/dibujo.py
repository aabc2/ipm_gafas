"""Utilidades de dibujo. Se usa PIL para el texto porque cv2.putText no
admite tildes ni la ñ."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROJO = (40, 40, 230)      # BGR
AMARILLO = (0, 210, 255)
VERDE = (60, 200, 60)
BLANCO = (255, 255, 255)
AZUL = (230, 140, 30)
MORADO = (180, 60, 160)


@lru_cache(maxsize=8)
def _fuente(tam: int):
    for nombre in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=tam)
    except TypeError:  # Pillow antiguo
        return ImageFont.load_default()


def texto(img: np.ndarray, txt: str, xy: tuple[int, int], color=BLANCO,
          fondo=(0, 0, 0), tam: int | None = None) -> np.ndarray:
    """Escribe texto con fondo sólido (legible sobre cualquier imagen)."""
    tam = tam or max(14, img.shape[1] // 55)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = _fuente(tam)
    x, y = int(xy[0]), int(xy[1])
    x0, y0, x1, y1 = d.textbbox((x, y), txt, font=f)
    pad = 4
    if y0 - pad < 0:  # si se sale por arriba, lo bajamos
        y += pad - y0
        x0, y0, x1, y1 = d.textbbox((x, y), txt, font=f)
    d.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=fondo[::-1])
    d.text((x, y), txt, font=f, fill=color[::-1])
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def banner(img: np.ndarray, txt: str, color=ROJO, max_lineas: int = 3) -> np.ndarray:
    """Aviso grande en la parte superior (tipo HUD de las gafas), en varias líneas."""
    import textwrap

    tam = max(18, img.shape[1] // 35)
    por_linea = max(20, int((img.shape[1] - 30) / (tam * 0.58)))
    lineas = textwrap.wrap(txt, por_linea)
    if len(lineas) > max_lineas:
        lineas = lineas[:max_lineas]
        lineas[-1] = lineas[-1][: por_linea - 3] + "..."
    return texto(img, "\n".join(lineas), (12, 12), color=BLANCO, fondo=color, tam=tam)


def caja(img: np.ndarray, xyxy, color, grosor: int | None = None) -> None:
    grosor = grosor or max(2, img.shape[1] // 300)
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, grosor)
