"""Funcionalidad 1 (parte visual): detectar y reconocer señales de tráfico.

1. DETECCIÓN: YOLO-World (detector de vocabulario abierto) con "traffic sign",
   "stop sign"... y "traffic light". El YOLO normal (COCO) solo conoce "stop sign".
2. SEMÁFOROS: su color se lee con HSV (rojo / ámbar / verde).
3. FORMA: las señales son casi cuadradas; las cajas muy anchas son paneles.
4. CLASIFICACIÓN de cada recorte:
   a) CLIP zero-shot: ¿es algo que no sabemos interpretar (señal informativa
      azul, panel, peaje...)? Se descarta y se menciona en la respuesta.
      ¿Es una señal de aparcamiento, que GTSRB no tiene?
   b) ResNet18 entrenada por nosotros en GTSRB (43 clases). Si duda
      (< conf_min_gtsrb), el recorte se descarta: no se pregunta a CLIP, que en
      GTSRB solo acierta el 27,5 % frente al 98,9 % de la ResNet.
   c) VALIDACIÓN CRUZADA: si CLIP ve claramente otra familia de señal (forma +
      color) que la de la clase de la ResNet, los dos modelos se contradicen y la
      señal no se da por buena.
5. OCR DE VELOCIDAD (EasyOCR): GTSRB no tiene 40, 90 ni 110 km/h, así que en
   las señales de velocidad el número se lee del propio recorte.

`self.traza` guarda qué se decidió con cada caja de la última imagen y por qué
(lo usa scripts/depurar_senales.py); `self.rechazados`, lo que se vio pero no
se sabe interpretar.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
import torch
from PIL import Image

from ..config import CONFIG, Config
from ..conocimiento.senales import (CLASES_VELOCIDAD, EXTRA, FAMILIAS, GTSRB, GTSRB_FAMILIA,
                                    NOMBRES_RECHAZO, PROMPTS_RECHAZO, SEMAFORO,
                                    VELOCIDADES_VALIDAS, Senal, velocidad)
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

# Orden de los prompts de "tipo" en CLIP: extras | familias | rechazo
_CLAVES_EXTRA = list(EXTRA)
_NOMBRES_FAMILIA = list(FAMILIAS)
_I_FAM = len(_CLAVES_EXTRA)
_I_RECHAZO = _I_FAM + len(_NOMBRES_FAMILIA)
PROMPT_SEMAFORO = "traffic light"


@dataclass
class SenalDetectada:
    clave: str            # "gtsrb:14", "extra:no_parar", "vel:40", "semaforo:rojo"
    senal: Senal
    confianza: float
    fuente: str           # "gtsrb", "clip", "gtsrb+ocr", "hsv"...
    caja: tuple[float, float, float, float]


class DetectorSenales:
    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        self.rechazados: list[str] = []   # lo que se vio pero no se sabe interpretar
        self.traza: list[dict] = []       # depuración: decisión tomada con cada caja

    # ---------------------------- modelos (carga perezosa) ------------- #
    @property
    def prompts(self) -> list[str]:
        p = list(self.cfg.prompts_senal)
        return p if PROMPT_SEMAFORO in p else p + [PROMPT_SEMAFORO]

    @cached_property
    def detector(self):
        from ultralytics import YOLO

        m = YOLO(self.cfg.yolo_world_modelo)
        m.set_classes(self.prompts)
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
        prompts_tipo = [p for p, _ in EXTRA.values()] + list(FAMILIAS.values()) + PROMPTS_RECHAZO
        prompts_gtsrb = [f"a traffic sign: {n}" for n in cg.GTSRB_EN]
        with torch.no_grad():
            def emb(textos):
                t = proc(text=textos, return_tensors="pt", padding=True).to(self.cfg.device)
                e = _tensor(modelo.get_text_features(**t))
                return e / e.norm(dim=-1, keepdim=True)
            return {
                "modelo": modelo, "proc": proc,
                "tipo": emb(prompts_tipo),
                "gtsrb": emb(prompts_gtsrb),
                "calzada": emb(list(PROMPTS_CALZADA + PROMPTS_NO_CALZADA)),
            }

    @cached_property
    def ocr(self):
        import easyocr

        return easyocr.Reader(["en"], gpu=self.cfg.device == "cuda", verbose=False)

    # ------------------------------------------------------------------ #
    def prob_calzada(self, img: np.ndarray) -> float:
        """Probabilidad (CLIP zero-shot) de que la imagen sea una carretera vista desde el coche."""
        emb = self._clip_imagen(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        p = (100 * emb @ self.clip["calzada"].T).softmax(-1)[0]
        return float(p[:len(PROMPTS_CALZADA)].sum())

    def es_calzada(self, img: np.ndarray) -> bool:
        return self.prob_calzada(img) >= self.cfg.conf_calzada

    def detectar(self, img: np.ndarray) -> list[SenalDetectada]:
        self.rechazados, self.traza = [], []
        r = self.detector.predict(img, conf=self.cfg.conf_senales, device=self.cfg.device,
                                  agnostic_nms=True, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        prompts = self.prompts
        resultado = []
        for caja, conf_det, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                       r.boxes.cls.cpu().numpy().astype(int)):
            caja = tuple(map(float, caja))
            t = {"caja": tuple(int(v) for v in caja), "prompt": prompts[cls],
                 "conf_det": round(float(conf_det), 2)}
            self.traza.append(t)

            if prompts[cls] == PROMPT_SEMAFORO:
                estado = color_semaforo(img, caja)
                t["decision"] = f"semáforo {estado or 'apagado o indeterminado'}"
                if estado:
                    resultado.append(SenalDetectada(f"semaforo:{estado}", SEMAFORO[estado],
                                                    float(conf_det), "hsv", caja))
                continue

            if not self._forma_valida(caja):
                t["decision"] = "descartada: demasiado ancha o alta para ser una señal (panel)"
                self.rechazados.append("un panel")
                continue
            recorte = self._recortar(img, caja)
            if recorte is None:
                t["decision"] = "descartada: demasiado pequeña"
                continue
            s = self.clasificar(recorte, t)
            if s is None:
                continue
            clave, senal, conf, fuente = s
            conf = conf * float(conf_det) ** 0.5
            t["decision"] = f"ACEPTADA: {senal.nombre} ({conf:.2f}, {fuente})"
            resultado.append(SenalDetectada(clave, senal, conf, fuente, caja))
        return resultado

    def _forma_valida(self, caja) -> bool:
        """Las señales son casi cuadradas (redondas, triangulares, octogonales).
        Un panel de dirección es mucho más ancho que alto."""
        x1, y1, x2, y2 = caja
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        return w / h <= self.cfg.max_ancho_alto_senal and h / w <= self.cfg.max_alto_ancho_senal

    @staticmethod
    def _recortar(img: np.ndarray, caja, margen: float = 0.1) -> Image.Image | None:
        x1, y1, x2, y2 = caja
        w, h = x2 - x1, y2 - y1
        if w < 12 or h < 12:          # demasiado pequeña para clasificar bien
            return None
        x1, y1 = max(0, int(x1 - margen * w)), max(0, int(y1 - margen * h))
        x2, y2 = min(img.shape[1], int(x2 + margen * w)), min(img.shape[0], int(y2 + margen * h))
        return Image.fromarray(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))

    # ------------------------------------------------------------------ #
    def clasificar(self, recorte: Image.Image, t: dict | None = None):
        """Devuelve (clave, Senal, confianza, fuente) o None. `t` recoge la traza."""
        t = t if t is not None else {}
        img_emb = self._clip_imagen(recorte)
        p_tipo = (100 * img_emb @ self.clip["tipo"].T).softmax(-1)[0]
        i = int(p_tipo.argmax())
        p_i = float(p_tipo[i])
        t["clip_tipo"] = f"{_nombre_tipo(i)} ({p_i:.2f})"

        # 1) CLIP: es algo que no sabemos interpretar -> se descarta y se recuerda
        if i >= _I_RECHAZO and p_i > 0.4:
            nombre = NOMBRES_RECHAZO[i - _I_RECHAZO]
            self.rechazados.append(nombre)
            t["decision"] = f"descartada por CLIP: es {nombre}"
            return None

        # 2) Señales que GTSRB no tiene (aparcamiento) -> CLIP. Compiten con las familias
        #    («señal de prohibición» también describe un «prohibido aparcar»), así que basta
        #    con que sea la más probable con un margen claro.
        if i < _I_FAM and p_i > self.cfg.conf_extra_clip:
            k = _CLAVES_EXTRA[i]
            return f"extra:{k}", EXTRA[k][1], p_i, "clip"

        familia_clip = _NOMBRES_FAMILIA[i - _I_FAM] if _I_FAM <= i < _I_RECHAZO and p_i > 0.5 else None
        familia_clip_debil = _NOMBRES_FAMILIA[i - _I_FAM] if _I_FAM <= i < _I_RECHAZO else None

        # 3) Nuestra ResNet entrenada en GTSRB
        pred = None
        if self.gtsrb is not None:
            modelo, tam = self.gtsrb
            x = cg.transform_eval(tam)(recorte).unsqueeze(0).to(self.cfg.device)
            with torch.no_grad():
                p = modelo(x).softmax(-1)[0]
            c = int(p.argmax())
            t["resnet"] = f"{cg.GTSRB_EN[c]} ({float(p[c]):.2f})"
            if float(p[c]) >= self.cfg.conf_min_gtsrb:
                pred = (c, float(p[c]), "gtsrb")
        else:
            # Plan B, solo si aún no se ha entrenado la ResNet: CLIP sobre las 43 clases
            p = (100 * img_emb @ self.clip["gtsrb"].T).softmax(-1)[0]
            c = int(p.argmax())
            t["clip43"] = f"{cg.GTSRB_EN[c]} ({float(p[c]):.2f})"
            if float(p[c]) >= 0.35:
                pred = (c, float(p[c]), "clip")

        # 4) Validación cruzada: ¿la familia de la clase coincide con lo que ve CLIP?
        if pred is not None and familia_clip:
            fam_pred = GTSRB_FAMILIA[pred[0]]
            p_fam_pred = float(p_tipo[_I_FAM + _NOMBRES_FAMILIA.index(fam_pred)])
            if fam_pred != familia_clip and p_fam_pred < 0.10:
                t["validacion"] = (f"contradicción: la ResNet dice {cg.GTSRB_EN[pred[0]]} ({fam_pred}) "
                                   f"y CLIP ve {familia_clip}")
                pred = None

        # 5) Límite de velocidad: se lee el número (GTSRB no tiene 40, 90 ni 110)
        es_velocidad = (pred is not None and pred[0] in CLASES_VELOCIDAD) or familia_clip == "velocidad"
        if es_velocidad and self.cfg.usar_ocr_velocidad:
            v = self.leer_velocidad(recorte)
            t["ocr"] = v
            if v is not None:
                conf = pred[1] if pred else p_i
                return f"vel:{v}", velocidad(v), max(conf, 0.6), (pred[2] if pred else "clip") + "+ocr"

        # 6) Las señales de aparcamiento son prohibiciones que GTSRB no tiene: si la ResNet no
        #    reconoce nada y CLIP ve una prohibición, se elige la de aparcamiento más probable.
        if pred is None and familia_clip_debil == "prohibicion":
            j = int(p_tipo[:_I_FAM].argmax())
            p_j = float(p_tipo[j])
            if p_j >= 0.15:
                t["extra_por_familia"] = f"{_CLAVES_EXTRA[j]} ({p_j:.2f})"
                return f"extra:{_CLAVES_EXTRA[j]}", EXTRA[_CLAVES_EXTRA[j]][1], p_j + p_i, "clip"

        if pred is None:
            t.setdefault("decision", "descartada: ningún modelo está seguro")
            return None
        c, conf, fuente = pred
        return f"gtsrb:{c}", GTSRB[c], conf, fuente

    def leer_velocidad(self, recorte: Image.Image) -> int | None:
        """Lee el número de una señal de velocidad con EasyOCR (solo dígitos)."""
        img = np.array(recorte.convert("RGB"))
        f = 160 / max(1, img.shape[0])      # el OCR falla con recortes diminutos
        if f > 1:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        try:
            lecturas = self.ocr.readtext(img, allowlist="0123456789", detail=1)
        except Exception as e:  # sin OCR seguimos con lo que diga el clasificador
            print(f"[Señales] OCR no disponible: {e}")
            self.cfg.usar_ocr_velocidad = False
            return None
        candidatos = [(conf, int(num)) for _, texto, conf in lecturas
                      for num in re.findall(r"\d{2,3}", texto) if int(num) in VELOCIDADES_VALIDAS]
        return max(candidatos)[1] if candidatos else None

    def _clip_imagen(self, recorte: Image.Image) -> torch.Tensor:
        c = self.clip
        with torch.no_grad():
            px = c["proc"](images=recorte, return_tensors="pt").to(self.cfg.device)
            e = _tensor(c["modelo"].get_image_features(**px))
        return e / e.norm(dim=-1, keepdim=True)


def _nombre_tipo(i: int) -> str:
    if i < _I_FAM:
        return f"extra:{_CLAVES_EXTRA[i]}"
    if i < _I_RECHAZO:
        return f"familia:{_NOMBRES_FAMILIA[i - _I_FAM]}"
    return f"rechazo:{NOMBRES_RECHAZO[i - _I_RECHAZO]}"


def color_semaforo(img: np.ndarray, caja) -> str | None:
    """Color de un semáforo por HSV: se cuentan los píxeles muy brillantes y
    saturados de cada color dentro de la caja. None si está apagado o no se ve."""
    x1, y1, x2, y2 = (int(v) for v in caja)
    rec = img[max(0, y1):y2, max(0, x1):x2]
    if rec.size == 0:
        return None
    hsv = cv2.cvtColor(rec, cv2.COLOR_BGR2HSV)
    encendido = (hsv[..., 1] > 90) & (hsv[..., 2] > 150)
    hue = hsv[..., 0]
    cuentas = {
        "rojo": int((encendido & ((hue <= 10) | (hue >= 165))).sum()),
        "ambar": int((encendido & (hue >= 12) & (hue <= 32)).sum()),
        "verde": int((encendido & (hue >= 40) & (hue <= 95)).sum()),
    }
    color, n = max(cuentas.items(), key=lambda kv: kv[1])
    if n < max(4, 0.01 * rec.shape[0] * rec.shape[1]):
        return None
    if color == "ambar":
        # Muchas carcasas de semáforo están pintadas de amarillo: una luz ámbar encendida
        # brilla casi en blanco (V ≥ 210); la pintura al sol se queda por debajo.
        m = encendido & (hue >= 12) & (hue <= 32)
        if np.percentile(hsv[..., 2][m], 90) < 210:
            return None
    return color


def _tensor(salida) -> torch.Tensor:
    """Compatibilidad: según la versión de transformers, get_*_features devuelve
    un tensor o un objeto con pooler_output."""
    return salida if isinstance(salida, torch.Tensor) else salida.pooler_output


def dibujar_senales(img: np.ndarray, senales: list[SenalDetectada]) -> np.ndarray:
    """Recuadra cada señal y pone su nombre debajo (o encima si no cabe),
    sin que las etiquetas se pisen entre sí ni se salgan de la imagen."""
    salida = img.copy()
    colores = {"semaforo:rojo": dibujo.ROJO, "semaforo:ambar": dibujo.AMARILLO, "semaforo:verde": dibujo.VERDE}
    for s in senales:
        dibujo.caja(salida, s.caja, colores.get(s.clave, dibujo.AZUL), max(3, img.shape[1] // 300))

    ocupados: list[tuple[int, int, int, int]] = []
    for s in sorted(senales, key=lambda s: s.caja[0]):
        txt = f"{s.senal.nombre.split(' (')[0]} ({s.confianza:.0%})"
        w, h = dibujo.medir(salida, txt)
        x1, y1, x2, y2 = map(int, s.caja)
        cx = (x1 + x2) // 2 - w // 2
        candidatos = [(cx, y2 + 8), (cx, y1 - h - 12)]                    # debajo, encima
        candidatos += [(cx, y2 + 8 + k * (h + 10)) for k in range(1, 4)]  # más abajo
        for x, y in candidatos:
            x, y = dibujo.dentro(salida, x, y, w, h)
            rect = (x, y, x + w, y + h)
            if not any(_solapan(rect, o) for o in ocupados):
                break
        ocupados.append(rect)
        color = colores.get(s.clave, dibujo.AZUL)
        color_txt = (0, 0, 0) if color == dibujo.AMARILLO else dibujo.BLANCO
        salida = dibujo.texto(salida, txt, (x, y), color=color_txt, fondo=color)
    return salida


def _solapan(a, b, margen: int = 4) -> bool:
    return not (a[2] + margen < b[0] or b[2] + margen < a[0] or a[3] + margen < b[1] or b[3] + margen < a[1])
