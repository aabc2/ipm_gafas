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
- Somnolencia: se vigila SIEMPRE, se pregunte lo que se pregunte (es un aviso
  de seguridad). Usa TODOS los frames, porque es muy barato (correlación de
  fase sobre una imagen de 320 px) y una cabezada dura menos de un segundo.
- Audio: la respuesta hablada al principio y cada aviso en el segundo exacto
  en que ocurre; se mezcla todo en una pista y se une al vídeo con ffmpeg.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import traduccion, tts
from .config import DIR_SALIDAS
from .conocimiento.razonamiento import (responder_descripcion, responder_senales, responder_somnolencia,
                                        responder_vehiculos)
from .intencion import Intencion
from .vision import dibujo
from .vision.general import dibujar_detecciones
from .vision.lineas import Linea, SuavizadorLineas, detectar_lineas, dibujar_lineas
from .vision.senales import dibujar_senales
from .vision.somnolencia import MonitorSomnolencia, dibujar_indicador
from .vision.vehiculos import resaltar

DURACION_BANNER_S = 2.0      # cuánto se ve el aviso en pantalla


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
    cabezadas: list[float] = field(default_factory=list)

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
    alertas_voz: list[tuple[float, str]] = []      # (segundo, texto) que se dirán en ese momento
    ids_avisados: set[int] = set()
    vistas_senales: Counter = Counter()
    mejores_senales: dict = {}
    suavizador = SuavizadorLineas()
    ultimos_vehiculos, ancho = [], 0
    monitor = MonitorSomnolencia(cfg)
    estado_sueno = None
    t_banner, txt_banner = -1e9, ""
    max_dets, objeto_en, descripcion = 0, None, None
    if ri.funcionalidad == 2:
        asistente.vehiculos.reiniciar_tracking()
    if ri.funcionalidad == 3 and ri.intencion != Intencion.DESCRIBIR:
        objeto_en = traduccion.es_a_en(ri.objeto)

    i = n = 0
    t = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        # Somnolencia: en todos los frames (barato y las cabezadas son rápidas)
        estado_sueno = monitor.actualizar(frame, t)
        if estado_sueno.alerta:
            alertas_voz.append((t, estado_sueno.alerta))
            avisos.append(f"{t:.1f}s: {estado_sueno.alerta}")
            t_banner, txt_banner = t, estado_sueno.alerta
        if (i - 1) % paso:
            continue
        n += 1
        frame = _redimensionar(frame, cfg.video_max_lado)
        ancho = frame.shape[1]

        if ri.funcionalidad == 1:
            senales = asistente.senales.detectar(frame)
            for s in senales:
                vistas_senales[s.clave] += 1
                if s.clave not in mejores_senales or s.confianza > mejores_senales[s.clave].confianza:
                    mejores_senales[s.clave] = s
            lineas = suavizador.actualizar(detectar_lineas(frame))
            salida = dibujar_lineas(frame, lineas) if ri.intencion in (Intencion.ADELANTAR, Intencion.APARCAR) else frame
            salida = dibujar_senales(salida, senales)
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
        elif ri.funcionalidad == 3:
            if ri.intencion == Intencion.DESCRIBIR:
                if descripcion is None:          # se describe el primer frame
                    descripcion = traduccion.en_a_es(asistente.general.describir(frame))
                salida = frame
            else:
                dets = asistente.general.buscar(frame, ri.objeto, objeto_en)
                max_dets = max(max_dets, len(dets))
                salida = dibujar_detecciones(frame, dets)
        elif ri.funcionalidad == 4:
            salida = dibujar_indicador(frame, estado_sueno, cfg)
        else:
            salida = frame

        if t - t_banner <= DURACION_BANNER_S or (estado_sueno and estado_sueno.alerta_activa):
            salida = dibujo.banner(salida, txt_banner or "¡Cuidado!", color=dibujo.ROJO)

        if escritor is None:
            h, w = salida.shape[:2]
            escritor = cv2.VideoWriter(str(ruta_mudo), cv2.VideoWriter_fourcc(*"mp4v"), fps_salida, (w, h))
        escritor.write(salida)
    cap.release()
    if escritor is not None:
        escritor.release()
    duracion = t
    cabezadas = list(monitor.cabezadas)

    # ---- Respuesta final ----
    if ri.funcionalidad == 1:
        fiables = [s for k, s in mejores_senales.items() if vistas_senales[k] >= 2] or list(mejores_senales.values())
        lineas_finales = [Linea(lado, suavizador.tipo(lado), "blanca", 0.0, 0, (0, 0), (0, 0))
                          for lado in ("izquierda", "derecha")]
        respuesta = responder_senales(ri.intencion, fiables, lineas_finales)
    elif ri.funcionalidad == 2:
        respuesta = responder_vehiculos(ri.intencion, ultimos_vehiculos, ancho, cfg.distancia_cerca_m)
        n_acerca = len(ids_avisados)
        if n_acerca:
            respuesta += f" Durante el trayecto he detectado {n_acerca} vehículo{'s' if n_acerca > 1 else ''} acercándose."
    elif ri.funcionalidad == 3:
        if ri.intencion == Intencion.DESCRIBIR:
            respuesta = responder_descripcion(descripcion or "")
        elif max_dets:
            respuesta = f"He marcado «{ri.objeto}» en el vídeo: como máximo he visto {max_dets} a la vez."
        else:
            respuesta = f"No he encontrado «{ri.objeto}» en el vídeo."
    elif ri.funcionalidad == 4:
        respuesta = responder_somnolencia(cabezadas)
    else:
        from .pipeline import AYUDA
        respuesta = AYUDA
    if ri.funcionalidad != 4 and cabezadas:
        respuesta += f" Además, he detectado {len(cabezadas)} cabezada{'s' if len(cabezadas) > 1 else ''}: cuidado con el sueño."

    # Pregunta sobre el sueño: el resumen se dice al FINAL (antes no se sabe).
    t_respuesta = duracion if ri.funcionalidad == 4 else 0.0
    ruta_audio = tts.sintetizar(respuesta, DIR_SALIDAS / nombre)
    ruta_final = _mezclar(ruta_mudo, [(t_respuesta, ruta_audio)] + _audios_alertas(alertas_voz, nombre),
                          DIR_SALIDAS / f"{nombre}.mp4")
    return ResultadoVideo(texto, ri, respuesta, ruta_final, ruta_audio, avisos, n,
                          time.perf_counter() - t_inicio, cabezadas)


def _audios_alertas(alertas: list[tuple[float, str]], nombre: str) -> list[tuple[float, Path]]:
    """Sintetiza cada aviso distinto una sola vez."""
    cache: dict[str, Path] = {}
    salida = []
    for t, txt in alertas:
        if txt not in cache:
            cache[txt] = tts.sintetizar(txt, DIR_SALIDAS / f"{nombre}_aviso{len(cache)}")
        salida.append((t, cache[txt]))
    return salida


def _mezclar(video: Path, audios: list[tuple[float, Path]], salida: Path, sr: int = 22050) -> Path:
    """Monta una pista con cada audio en su segundo, la une al vídeo y recodifica
    a H.264 (reproducible en el navegador y en Gradio)."""
    if shutil.which("ffmpeg") is None:
        print("[Vídeo] ffmpeg no está instalado: devuelvo el vídeo sin audio.")
        return video
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for k, (t, ruta) in enumerate(audios):
            wav = Path(tmp) / f"{k}.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(ruta), "-ac", "1",
                            "-ar", str(sr), str(wav)], check=True)
            datos, _ = sf.read(str(wav), dtype="float32")
            clips.append((int(t * sr), datos))
        largo = max(inicio + len(d) for inicio, d in clips)
        pista = np.zeros(largo, np.float32)
        for inicio, d in clips:
            pista[inicio:inicio + len(d)] += d
        pista = np.clip(pista, -1.0, 1.0)
        ruta_pista = Path(tmp) / "pista.wav"
        sf.write(str(ruta_pista), pista, sr)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(ruta_pista),
               "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-map", "0:v", "-map", "1:a", str(salida)]
        subprocess.run(cmd, check=True)
    video.unlink(missing_ok=True)
    return salida
