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


PAD = 4


def _tam_auto(img: np.ndarray) -> int:
    return max(14, img.shape[1] // 55)


def medir(img: np.ndarray, txt: str, tam: int | None = None) -> tuple[int, int]:
    """Ancho y alto (en píxeles, con el fondo incluido) que ocupará un texto."""
    f = _fuente(tam or _tam_auto(img))
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("RGB", (1, 1))).multiline_textbbox((0, 0), txt, font=f)
    return x1 - x0 + 2 * PAD, y1 - y0 + 2 * PAD


def dentro(img: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[int, int]:
    """Ajusta (x, y) para que un rectángulo w x h quepa entero en la imagen."""
    alto, ancho = img.shape[:2]
    x = int(min(max(0, x), max(0, ancho - w)))
    y = int(min(max(0, y), max(0, alto - h)))
    return x, y


def texto(img: np.ndarray, txt: str, xy: tuple[int, int], color=BLANCO,
          fondo=(0, 0, 0), tam: int | None = None) -> np.ndarray:
    """Escribe texto con fondo sólido (legible sobre cualquier imagen).
    (x, y) es la esquina superior izquierda del fondo; nunca se sale de la imagen."""
    tam = tam or _tam_auto(img)
    w, h = medir(img, txt, tam)
    x, y = dentro(img, xy[0], xy[1], w, h)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = _fuente(tam)
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=fondo[::-1])
    # Compensar el desplazamiento interno de la fuente para centrar en el fondo
    ox, oy, _, _ = d.multiline_textbbox((0, 0), txt, font=f)
    d.multiline_text((x + PAD - ox, y + PAD - oy), txt, font=f, fill=color[::-1])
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
