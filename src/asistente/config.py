"""Configuración central del asistente.

Todo lo que se puede ajustar (modelos, umbrales, rutas) está aquí para poder
justificarlo y cambiarlo en un único sitio.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DIR_MODELOS = RAIZ / "models"
DIR_DATOS = RAIZ / "data"
DIR_SALIDAS = RAIZ / "outputs"


def dispositivo() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Config:
    device: str = field(default_factory=dispositivo)

    # --- Voz ---
    whisper_modelo: str = "small"          # tiny / base / small / medium / turbo
    idioma: str = "es"
    tts_motor: str = "gtts"                # "gtts" (online) o "mms" (offline, facebook/mms-tts-spa)

    # --- Intención ---
    usar_zero_shot: bool = False           # True = clasificador NLI si las reglas no deciden
    zero_shot_modelo: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

    # --- Funcionalidad 2: vehículos ---
    yolo_seg_modelo: str = str(DIR_MODELOS / "yolo11s-seg.pt")   # se descarga sola la 1ª vez
    conf_vehiculos: float = 0.35
    fov_horizontal_grados: float = 70.0    # FOV aproximado de la cámara (calibrar si se conoce)
    metodo_distancia: str = "pinhole"      # "pinhole" o "depth"
    depth_modelo: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    distancia_cerca_m: float = 10.0
    distancia_media_m: float = 25.0

    # --- Funcionalidad 1: señales ---
    yolo_world_modelo: str = str(DIR_MODELOS / "yolov8s-worldv2.pt")
    prompts_senal: tuple[str, ...] = ("traffic sign", "stop sign", "road sign")
    conf_senales: float = 0.15
    gtsrb_pesos: Path = DIR_MODELOS / "gtsrb_resnet18.pt"
    gtsrb_img_size: int = 64
    conf_min_gtsrb: float = 0.55           # por debajo, se consulta a CLIP
    conf_min_senal: float = 0.40           # confianza final mínima para mostrar/usar una señal
    max_ancho_alto_senal: float = 1.35     # cajas más anchas que esto son paneles, no señales
    max_alto_ancho_senal: float = 2.2      # cajas más altas que esto tampoco son una señal
    usar_ocr_velocidad: bool = True        # leer el número de las señales de velocidad (GTSRB no tiene 40, 90...)
    clip_modelo: str = "openai/clip-vit-base-patch32"

    # --- Funcionalidad 1: líneas ---
    usar_segmentacion_carretera: bool = True   # SegFormer: buscar líneas solo sobre la calzada
    segformer_modelo: str = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"  # b2 = más preciso
    tipo_vehiculo: str = "turismo"         # "turismo" o "camion": cambia qué señales te afectan

    # --- Vídeo ---
    video_fps_proceso: float = 5.0         # frames por segundo que se analizan
    video_max_lado: int = 960              # redimensionado para ahorrar cómputo
    umbral_acercamiento_mps: float = 1.5   # m/s de reducción de distancia => "se acerca"


CONFIG = Config()
