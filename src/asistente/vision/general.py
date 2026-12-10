"""Funcionalidad 3: preguntas libres sobre cualquier escena (visión + lenguaje).

El enunciado pide que el asistente no se quede en un dominio: tiene que
funcionar también con una foto de una cocina, un parque o una tienda. Aquí
todos los modelos unen IMAGEN y TEXTO (transformers), a diferencia de la F1
(clasificador entrenado + OCR) y la F2 (profundidad y movimiento):

- BUSCAR / CONTAR: Grounding DINO, detector de vocabulario abierto que localiza
  en la imagen lo que dice una frase («a dog.»). Para contar se mira además la
  imagen en un mosaico de 2x2 trozos solapados, porque la gente pequeña del
  fondo de una multitud se pierde (técnica tipo SAHI).
- PREGUNTA LIBRE: BLIP-VQA responde a cualquier pregunta sobre la imagen
  («¿de qué color es el coche?», «¿es de noche?»).
- DESCRIBIR: BLIP genera una descripción de la escena.
Las preguntas y respuestas se traducen con MarianMT (los modelos van en inglés).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from ..config import CONFIG, Config
from . import dibujo


@dataclass
class Deteccion:
    etiqueta: str                                  # lo que dijo el usuario ("papelera")
    confianza: float
    caja: tuple[float, float, float, float]

    def lado(self, ancho_img: int) -> str:
        cx = (self.caja[0] + self.caja[2]) / 2
        if cx < ancho_img / 3:
            return "a la izquierda"
        if cx > 2 * ancho_img / 3:
            return "a la derecha"
        return "en el centro"


class DetectorGeneral:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg

    def _transformers(self):
        from ..herramientas import preparar_transformers
        preparar_transformers()

    @cached_property
    def grounding(self):
        self._transformers()
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        nombre = self.cfg.general_detector_modelo
        return (AutoProcessor.from_pretrained(nombre),
                AutoModelForZeroShotObjectDetection.from_pretrained(nombre).to(self.cfg.device).eval())

    @cached_property
    def captioner(self):
        self._transformers()
        from transformers import BlipForConditionalGeneration, BlipProcessor

        proc = BlipProcessor.from_pretrained(self.cfg.caption_modelo)
        modelo = BlipForConditionalGeneration.from_pretrained(self.cfg.caption_modelo).to(self.cfg.device).eval()
        return proc, modelo

    @cached_property
    def vqa(self):
        self._transformers()
        from transformers import BlipForQuestionAnswering, BlipProcessor

        proc = BlipProcessor.from_pretrained(self.cfg.vqa_modelo)
        modelo = BlipForQuestionAnswering.from_pretrained(self.cfg.vqa_modelo).to(self.cfg.device).eval()
        return proc, modelo

    # ------------------------------------------------------------------ #
    def _detectar(self, pil, objeto_en: str, umbral: float):
        """Cajas (N, 4) y confianzas (N,) de Grounding DINO para un trozo de imagen."""
        import torch

        proc, modelo = self.grounding
        entrada = proc(images=pil, text=f"a {objeto_en}.", return_tensors="pt").to(self.cfg.device)
        with torch.no_grad():
            salida = modelo(**entrada)
        r = proc.post_process_grounded_object_detection(salida, entrada.input_ids, threshold=umbral,
                                                        text_threshold=umbral, target_sizes=[pil.size[::-1]])[0]
        return r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()

    def buscar(self, img: np.ndarray, objeto_es: str, objeto_en: str, contar: bool = False) -> list[Deteccion]:
        """Detecta `objeto_en` (en inglés). Con contar=True usa también el mosaico."""
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        umbral = self.cfg.conf_conteo if contar else self.cfg.conf_general
        cajas, confs = self._detectar(pil, objeto_en, umbral)
        if contar and self.cfg.mosaico_conteo > 1:
            todas, todas_c = [cajas], [confs]
            for (x0, y0, x1, y1) in trozos(pil.size, self.cfg.mosaico_conteo):
                c, s = self._detectar(pil.crop((x0, y0, x1, y1)), objeto_en, umbral)
                c, s = quitar_cortadas(c, s, (x0, y0, x1, y1), pil.size)
                todas.append(c + np.array([x0, y0, x0, y0]))
                todas_c.append(s)
            cajas, confs = fusionar(np.concatenate(todas), np.concatenate(todas_c))
        dets = [Deteccion(objeto_es, float(c), tuple(map(float, b))) for b, c in zip(cajas, confs)]
        return sorted(dets, key=lambda d: -d.confianza)

    def preguntar(self, img: np.ndarray, pregunta_en: str) -> str:
        """Respuesta corta (en inglés) de BLIP-VQA a una pregunta sobre la imagen."""
        import torch
        from PIL import Image

        proc, modelo = self.vqa
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            entrada = proc(images=pil, text=pregunta_en, return_tensors="pt").to(self.cfg.device)
            salida = modelo.generate(**entrada, max_new_tokens=10)
        return proc.decode(salida[0], skip_special_tokens=True).strip()

    def describir(self, img: np.ndarray) -> str:
        """Descripción corta de la escena, en inglés."""
        import torch
        from PIL import Image

        proc, modelo = self.captioner
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            entrada = proc(images=pil, return_tensors="pt").to(self.cfg.device)
            # Búsqueda por haces: con la voraz (1 haz) BLIP a veces se inventa frases
            # raras ("person and person are the only players in the world").
            salida = modelo.generate(**entrada, max_new_tokens=40, num_beams=3, repetition_penalty=1.3)
        return proc.decode(salida[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------- #
#  Mosaico para contar (los objetos pequeños se ven mejor en un trozo ampliado)
# ---------------------------------------------------------------------- #
def trozos(tam: tuple[int, int], n: int, solape: float = 0.25) -> list[tuple[int, int, int, int]]:
    """n x n trozos solapados de una imagen de tamaño (ancho, alto)."""
    W, H = tam
    tw, th = W / n, H / n
    return [(max(0, int(i * tw - solape * tw)), max(0, int(j * th - solape * th)),
             min(W, int((i + 1) * tw + solape * tw)), min(H, int((j + 1) * th + solape * th)))
            for i in range(n) for j in range(n)]


def quitar_cortadas(cajas, confs, trozo, tam, margen: int = 3):
    """Quita las cajas que tocan un borde INTERIOR del trozo: ese objeto está
    cortado y, gracias al solape, aparece entero en el trozo de al lado."""
    if len(cajas) == 0:
        return cajas, confs
    x0, y0, x1, y1 = trozo
    W, H = tam
    cortada = (((cajas[:, 0] < margen) & (x0 > 0)) | ((cajas[:, 1] < margen) & (y0 > 0))
               | ((cajas[:, 2] > x1 - x0 - margen) & (x1 < W)) | ((cajas[:, 3] > y1 - y0 - margen) & (y1 < H)))
    return cajas[~cortada], confs[~cortada]


def fusionar(cajas, confs, umbral: float = 0.6):
    """Une las detecciones repetidas: si una caja queda casi entera dentro de
    otra (intersección / área de la menor > umbral), se queda la más segura."""
    orden = np.argsort(-confs)
    cajas, confs = cajas[orden], confs[orden]
    area = (cajas[:, 2] - cajas[:, 0]) * (cajas[:, 3] - cajas[:, 1])
    quedan: list[int] = []
    for i in range(len(cajas)):
        repetida = False
        for j in quedan:
            iw = min(cajas[i, 2], cajas[j, 2]) - max(cajas[i, 0], cajas[j, 0])
            ih = min(cajas[i, 3], cajas[j, 3]) - max(cajas[i, 1], cajas[j, 1])
            if iw > 0 and ih > 0 and iw * ih / max(1e-6, min(area[i], area[j])) > umbral:
                repetida = True
                break
        if not repetida:
            quedan.append(i)
    return cajas[quedan], confs[quedan]


def dibujar_detecciones(img: np.ndarray, dets: list[Deteccion]) -> np.ndarray:
    salida = img.copy()
    grosor = max(3, img.shape[1] // 300)
    for d in dets:
        dibujo.caja(salida, d.caja, dibujo.MORADO, grosor)
    if len(dets) <= 12:                        # en multitudes, las etiquetas taparían la imagen
        for d in dets:
            salida = dibujo.texto(salida, f"{d.etiqueta} ({d.confianza:.0%})", (d.caja[0], d.caja[1] - 30),
                                  fondo=dibujo.MORADO)
    return salida
