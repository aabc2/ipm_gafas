"""Procesado de vídeo (puntuación extra).

Decisiones de diseño (justificar en la memoria):
- Muestreo de frames: se analizan `video_fps_proceso` fps (5 por defecto), no
  los 30 del vídeo. Entre dos frames seguidos casi no cambia nada y se
  divide el coste por 6.
- Redimensionado a `video_max_lado` px: menos VRAM y más velocidad.
- Tracking con ByteTrack: el mismo vehículo conserva su ID entre frames y así
  se puede medir si su distancia DISMINUYE (= se acerca) -> aviso proactivo.
- Señales: se acumulan a lo largo del vídeo y solo se aceptan las vistas en
  >= 2 frames (filtra falsos positivos de un solo frame).
- Líneas: voto por mayoría en los últimos frames (SuavizadorLineas).
- Al final se genera la respuesta hablada y se mezcla con el vídeo (ffmpeg).
"""
from __future__ import annotations

import shutil
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from . import tts
from .config import DIR_SALIDAS
from .intencion import Intencion
from .conocimiento.razonamiento import responder_senales, responder_vehiculos
from .vision import dibujo
from .vision.lineas import Linea, SuavizadorLineas, dibujar_lineas
from .vision.senales import dibujar_senales
from .vision.vehiculos import resaltar


@dataclass
class ResultadoVideo:
    transcripcion: str
    intencion: object
    respuesta: str
    ruta_video: Path
    ruta_audio: Path | None
    avisos: list[str] = field(default_factory=list)
    frames_procesados: int = 0
    segundos_proceso: float = 0.0

    def resumen(self) -> str:
        return (f"Transcripción: {self.transcripcion}\nIntención: {self.intencion.intencion.value}\n"
                f"Respuesta: {self.respuesta}\nAvisos: {self.avisos}\n"
                f"{self.frames_procesados} frames en {self.segundos_proceso:.1f}s")


def _redimensionar(frame, max_lado: int):
    h, w = frame.shape[:2]
    f = max_lado / max(h, w)
    return cv2.resize(frame, (int(w * f), int(h * f))) if f < 1 else frame


def procesar_video(asistente, video, audio=None, texto=None, nombre_salida=None) -> ResultadoVideo:
    cfg = asistente.cfg
    texto, ri = asistente.entender(audio, texto)
    nombre = nombre_salida or f"video_{int(time.time())}"
    DIR_SALIDAS.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    paso = max(1, round(fps / cfg.video_fps_proceso))
    fps_salida = fps / paso

    ruta_mudo = DIR_SALIDAS / f"{nombre}_mudo.mp4"
    escritor = None
    t_inicio = time.perf_counter()
    avisos: list[str] = []
    ids_avisados: set[int] = set()
    vistas_senales: Counter = Counter()
    mejores_senales: dict = {}
    suavizador = SuavizadorLineas()
    otros: list[str] = []
    usa_lineas = ri.intencion in (Intencion.ADELANTAR, Intencion.APARCAR)
    ultimos_vehiculos, ancho = [], 0
    if ri.funcionalidad == 2:
        asistente.vehiculos.reiniciar_tracking()

    i = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % paso:
            i += 1
            continue
        t = i / fps
        i += 1
        n += 1
        frame = _redimensionar(frame, cfg.video_max_lado)
        ancho = frame.shape[1]

        if ri.funcionalidad == 1:
            senales = asistente.senales.detectar(frame)
            for s in senales:
                vistas_senales[s.clave] += 1
                if s.clave not in mejores_senales or s.confianza > mejores_senales[s.clave].confianza:
                    mejores_senales[s.clave] = s
            otros.extend(asistente.senales.rechazados)
            if usa_lineas:
                lineas = suavizador.actualizar(asistente.lineas(frame))
                frame = dibujar_lineas(frame, lineas)
            salida = dibujar_senales(frame, senales)
        elif ri.funcionalidad == 2:
            vehiculos = asistente.vehiculos.detectar(frame, track=True, t=t)
            ultimos_vehiculos = vehiculos or ultimos_vehiculos
            salida = resaltar(frame, vehiculos, asistente.vehiculos)
            for v in vehiculos:
                if v.se_acerca:
                    salida = dibujo.banner(salida, f"¡Cuidado! {v.nombre} acercándose {v.lado(ancho)}")
                    if v.id_track not in ids_avisados:
                        ids_avisados.add(v.id_track)
                        avisos.append(f"{t:.1f}s: {v.nombre} {v.lado(ancho)} a {v.distancia_m:.0f} m, "
                                      f"acercándose a {v.velocidad_acercamiento:.1f} m/s")
        else:
            salida = frame

        if escritor is None:
            h, w = salida.shape[:2]
            escritor = cv2.VideoWriter(str(ruta_mudo), cv2.VideoWriter_fourcc(*"mp4v"), fps_salida, (w, h))
        escritor.write(salida)
    cap.release()
    if escritor is not None:
        escritor.release()

    # ---- Respuesta final ----
    if ri.funcionalidad == 1:
        fiables = [s for k, s in mejores_senales.items() if vistas_senales[k] >= 2] or list(mejores_senales.values())
        lineas_finales = [Linea(lado, suavizador.tipo(lado), "blanca", 0.0, 0, (0, 0), (0, 0))
                          for lado in ("izquierda", "derecha")]
        respuesta = responder_senales(ri.intencion, fiables, lineas_finales, cfg.tipo_vehiculo, otros)
    elif ri.funcionalidad == 2:
        respuesta = responder_vehiculos(ri.intencion, ultimos_vehiculos, ancho, cfg.distancia_cerca_m)
        if avisos:
            respuesta += f" Durante el trayecto he detectado {len(avisos)} vehículo{'s' if len(avisos) > 1 else ''} acercándose."
    else:
        from .pipeline import AYUDA
        respuesta = AYUDA

    ruta_audio = tts.sintetizar(respuesta, DIR_SALIDAS / nombre)
    ruta_final = _mezclar(ruta_mudo, ruta_audio, DIR_SALIDAS / f"{nombre}.mp4")
    return ResultadoVideo(texto, ri, respuesta, ruta_final, ruta_audio, avisos, n,
                          time.perf_counter() - t_inicio)


def _mezclar(video: Path, audio: Path, salida: Path) -> Path:
    """Recodifica a H.264 (reproducible en navegador/Gradio) y añade la voz."""
    if shutil.which("ffmpeg") is None:
        print("[Vídeo] ffmpeg no está instalado: devuelvo el vídeo sin audio.")
        return video
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio),
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-map", "0:v", "-map", "1:a", str(salida)]
    subprocess.run(cmd, check=True)
    video.unlink(missing_ok=True)
    return salida
