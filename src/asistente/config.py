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
    dir_salidas: Path = DIR_SALIDAS        # dónde se guardan imágenes, audios y vídeos generados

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
    # Describir también la forma sube la detección de 8 a 9 de 10 señales en las pruebas
    # sin añadir falsos positivos en fotos sin señales.
    prompts_senal: tuple[str, ...] = ("traffic sign", "stop sign", "road sign", "speed limit sign",
                                      "warning sign", "circular traffic sign", "triangular road sign")
    conf_senales: float = 0.15
    gtsrb_pesos: Path = DIR_MODELOS / "gtsrb_resnet18.pt"
    gtsrb_img_size: int = 64
    # Con 0,8 la ResNet acepta el 97,8 % de las señales del test de GTSRB y acierta el
    # 99,7 % de las que acepta; lo que no conoce (señales cortadas, carteles) se queda en ~0,6.
    conf_min_gtsrb: float = 0.8
    conf_calzada: float = 0.5              # P(CLIP) mínima de "carretera vista desde el coche" para buscar líneas
    clip_modelo: str = "openai/clip-vit-base-patch32"

    # --- Funcionalidad 3: cualquier objeto y escena (generalización) ---
    conf_general: float = 0.15             # YOLO-World con el objeto que pida el usuario
    # A 640 px la gente del fondo de una multitud se pierde (plaza: 20 personas -> 48 a 1280 px)
    imgsz_general: int = 1280
    caption_modelo: str = "Salesforce/blip-image-captioning-base"   # describir la escena (en inglés)
    traductor_es_en: str = "Helsinki-NLP/opus-mt-es-en"
    traductor_en_es: str = "Helsinki-NLP/opus-mt-en-es"

    # --- Funcionalidad 4: somnolencia (cabezadas) ---
    somnolencia_ancho_px: int = 320        # se analiza una versión pequeña del frame
    cabezada_umbral_grados: float = 15.0   # cuánto tiene que bajar la mirada respecto a lo normal
    cabezada_t_min: float = 0.2            # s abajo: una cabezada real cae y rebota en ~0,3 s
    cabezada_t_bajada_max: float = 1.0     # s máximos para bajar (más lento = cuesta, no cabezada)
    somnolencia_tau_base: float = 4.0      # s de la media móvil que define "mirada normal"
    somnolencia_ventana: float = 60.0      # s: varias cabezadas en esta ventana = aviso fuerte

    # --- Vídeo ---
    video_fps_proceso: float = 5.0         # frames por segundo que se analizan
    video_max_lado: int = 960              # redimensionado para ahorrar cómputo
    umbral_acercamiento_mps: float = 1.5   # m/s de reducción de distancia => "se acerca"


CONFIG = Config()
