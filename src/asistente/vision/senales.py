"""Funcionalidad 1 (parte visual): detectar y reconocer señales de tráfico.

1. DETECCIÓN: YOLO-World (detector de vocabulario abierto) con el texto
   "traffic sign". El YOLO normal (COCO) solo conoce "stop sign".
2. CLASIFICACIÓN de cada recorte:
   a) ResNet18 entrenada por nosotros en GTSRB (43 clases).
   b) CLIP zero-shot para las señales que GTSRB no tiene (aparcamiento) y, solo
      mientras no se haya entrenado la ResNet, para las 43 clases.
   Si la ResNet duda (< conf_min_gtsrb), el recorte se descarta: suele ser algo
   que no es una señal de GTSRB.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
import torch
from PIL import Image

from ..config import CONFIG, Config
from ..conocimiento.senales import EXTRA, GTSRB, PROMPTS_OTRAS, Senal
from . import clasificador_gtsrb as cg
from . import dibujo


# Para decidir si la imagen es una carretera vista desde el coche antes de buscar
# líneas: sin esta comprobación, cualquier cosa clara y alargada (una acera al
# sol, el cuello de una camisa) puede parecer una línea discontinua.
PROMPTS_CALZADA = ("a photo of a road with lane markings, taken from inside a car",
                   "a dashcam photo of a highway",
                   "a photo of a street seen from the driver's seat")
PROMPTS_NO_CALZADA = ("a photo of a sidewalk", "a photo of people", "a photo of a room indoors",
                      "a photo of a desk with a laptop", "a photo of a bus", "a photo of a city square",
                      "a drawing")


@dataclass
class SenalDetectada:
    clave: str            # "gtsrb:14" o "extra:no_parar"
    senal: Senal
    confianza: float
    fuente: str           # "gtsrb" o "clip"
    caja: tuple[float, float, float, float]


class DetectorSenales:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg

    # ---------------------------- modelos (carga perezosa) ------------- #
    @cached_property
    def detector(self):
        from ultralytics import YOLO

        m = YOLO(self.cfg.yolo_world_modelo)
        m.set_classes(list(self.cfg.prompts_senal))
        return m

    @cached_property
    def gtsrb(self):
        r = cg.cargar(self.cfg.gtsrb_pesos, self.cfg.device)
        if r is None:
            print(f"[Señales] No encuentro {self.cfg.gtsrb_pesos}. Ejecuta "
                  "`uv run scripts/entrenar_gtsrb.py`. Mientras tanto uso solo CLIP.")
        return r

    @cached_property
    def clip(self):
        from ..herramientas import preparar_transformers
        preparar_transformers()
        from transformers import CLIPModel, CLIPProcessor

        modelo = CLIPModel.from_pretrained(self.cfg.clip_modelo).to(self.cfg.device).eval()
        proc = CLIPProcessor.from_pretrained(self.cfg.clip_modelo)
        # Prompts: extras + resto de tipos + las 43 de GTSRB (para el plan B)
        prompts_extra = [p for p, _ in EXTRA.values()]
        prompts_gtsrb = [f"a traffic sign: {n}" for n in cg.GTSRB_EN]
        with torch.no_grad():
            def emb(textos):
                t = proc(text=textos, return_tensors="pt", padding=True).to(self.cfg.device)
                e = _tensor(modelo.get_text_features(**t))
                return e / e.norm(dim=-1, keepdim=True)
            return {
                "modelo": modelo, "proc": proc,
                "extra": emb(prompts_extra + PROMPTS_OTRAS),
                "gtsrb": emb(prompts_gtsrb),
                "calzada": emb(list(PROMPTS_CALZADA + PROMPTS_NO_CALZADA)),
            }

    # ------------------------------------------------------------------ #
    def prob_calzada(self, img: np.ndarray) -> float:
        """Probabilidad (CLIP zero-shot) de que la imagen sea una carretera vista desde el coche."""
        emb = self._clip_imagen(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        p = (100 * emb @ self.clip["calzada"].T).softmax(-1)[0]
        return float(p[:len(PROMPTS_CALZADA)].sum())

    def es_calzada(self, img: np.ndarray) -> bool:
        return self.prob_calzada(img) >= self.cfg.conf_calzada

    def detectar(self, img: np.ndarray) -> list[SenalDetectada]:
        r = self.detector.predict(img, conf=self.cfg.conf_senales, device=self.cfg.device,
                                  agnostic_nms=True, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        resultado = []
        for caja, conf_det in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            recorte = self._recortar(img, caja)
            if recorte is None:
                continue
            s = self.clasificar(recorte)
            if s is not None:
                clave, senal, conf, fuente = s
                resultado.append(SenalDetectada(clave, senal, conf * float(conf_det) ** 0.5,
                                                fuente, tuple(map(float, caja))))
        return resultado

    @staticmethod
    def _recortar(img: np.ndarray, caja, margen: float = 0.1) -> Image.Image | None:
        x1, y1, x2, y2 = caja
        w, h = x2 - x1, y2 - y1
        if w < 12 or h < 12:          # demasiado pequeña para clasificar bien
            return None
        if not 0.5 <= w / h <= 2.0:   # una señal es casi cuadrada: si no, está cortada o no es una señal
            return None
        x1, y1 = max(0, int(x1 - margen * w)), max(0, int(y1 - margen * h))
        x2, y2 = min(img.shape[1], int(x2 + margen * w)), min(img.shape[0], int(y2 + margen * h))
        return Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))

    # ------------------------------------------------------------------ #
    def clasificar(self, recorte: Image.Image):
        """Devuelve (clave, Senal, confianza, fuente) o None si no es una señal conocida."""
        # 1) ¿Es una de las señales extra (aparcamiento)? -> CLIP
        img_emb = self._clip_imagen(recorte)
        probs_extra = (100 * img_emb @ self.clip["extra"].T).softmax(-1)[0]
        i = int(probs_extra.argmax())
        claves_extra = list(EXTRA)
        if i < len(claves_extra) and float(probs_extra[i]) > 0.5:
            k = claves_extra[i]
            return f"extra:{k}", EXTRA[k][1], float(probs_extra[i]), "clip"

        # 2) Nuestra ResNet entrenada en GTSRB
        if self.gtsrb is not None:
            modelo, tam = self.gtsrb
            x = cg.transform_eval(tam)(recorte).unsqueeze(0).to(self.cfg.device)
            with torch.no_grad():
                p = modelo(x).softmax(-1)[0]
            c = int(p.argmax())
            if float(p[c]) >= self.cfg.conf_min_gtsrb:
                return f"gtsrb:{c}", GTSRB[c], float(p[c]), "gtsrb"

            # La ResNet duda: no es una señal de GTSRB (o está muy mal vista). No se
            # pregunta a CLIP, que en el test de GTSRB solo acierta el 27 % frente
            # al 98,9 % de la ResNet (scripts/comparar_clip_gtsrb.py).
            return None

        # 3) Plan B, solo si aún no se ha entrenado la ResNet: CLIP zero-shot sobre las 43 clases
        p = (100 * img_emb @ self.clip["gtsrb"].T).softmax(-1)[0]
        c = int(p.argmax())
        if float(p[c]) >= 0.35:
            return f"gtsrb:{c}", GTSRB[c], float(p[c]), "clip"
        return None

    def _clip_imagen(self, recorte: Image.Image) -> torch.Tensor:
        c = self.clip
        with torch.no_grad():
            px = c["proc"](images=recorte, return_tensors="pt").to(self.cfg.device)
            e = _tensor(c["modelo"].get_image_features(**px))
        return e / e.norm(dim=-1, keepdim=True)


def _tensor(salida) -> torch.Tensor:
    """Compatibilidad: según la versión de transformers, get_*_features devuelve
    un tensor o un objeto con pooler_output."""
    return salida if isinstance(salida, torch.Tensor) else salida.pooler_output


def dibujar_senales(img: np.ndarray, senales: list[SenalDetectada]) -> np.ndarray:
    salida = img.copy()
    for s in senales:
        dibujo.caja(salida, s.caja, dibujo.AZUL, max(3, img.shape[1] // 300))
    for s in senales:
        nombre = s.senal.nombre.split(" (")[0]
        salida = dibujo.texto(salida, f"{nombre} ({s.confianza:.0%})",
                              (s.caja[0], s.caja[3] + 6), fondo=dibujo.AZUL)
    return salida
