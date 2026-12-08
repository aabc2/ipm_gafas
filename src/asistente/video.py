"""Procesado de vídeo (puntuación extra).

Bucle genérico: no sabe nada de señales ni de coches. Para cada frame:
  - todos los procesadores OBSERVAN el frame (resolución y frecuencia completas;
    lo usa, por ejemplo, la vigilancia de cabezadas),
  - en los frames muestreados, la sesión de la funcionalidad pedida y los
    monitores lo ANOTAN.
Al final se junta la respuesta y se monta el audio: la respuesta al principio
(o al final, si solo se sabe al acabar) y cada aviso en su segundo.

Decisiones de diseño (justificar en la memoria):
- Muestreo: se analizan `video_fps_proceso` fps (5 por defecto), no los 30 del
  vídeo. Entre dos frames seguidos casi no cambia nada y se divide el coste por 6.
- Redimensionado a `video_max_lado` px: menos VRAM y más velocidad.
- Monitores siempre activos: la vigilancia de cabezadas funciona se pregunte lo
  que se pregunte, porque es un aviso de seguridad.
"""
from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import tts
from .funcionalidades import Aviso, ProcesadorVideo
from .herramientas import LectorVideo


@dataclass
class ResultadoVideo:
    transcripcion: str
    intencion: object
    respuesta: str
    ruta_video: Path
    ruta_audio: Path | None
    avisos: list[Aviso] = field(default_factory=list)
    frames_procesados: int = 0
    segundos_proceso: float = 0.0
    duracion: float = 0.0

    def resumen(self) -> str:
        avisos = "\n".join(f"  {a.t:5.1f}s [{a.origen}] {a.texto}" for a in self.avisos) or "  (ninguno)"
        return (f"Transcripción: {self.transcripcion}\nIntención: {self.intencion.intencion.value} "
                f"-> funcionalidad: {self.intencion.funcionalidad}\nRespuesta: {self.respuesta}\n"
                f"Avisos:\n{avisos}\n"
                f"{self.frames_procesados} frames analizados de {self.duracion:.1f}s de vídeo "
                f"en {self.segundos_proceso:.1f}s")


def _redimensionar(frame, max_lado: int):
    h, w = frame.shape[:2]
    f = max_lado / max(h, w)
    return cv2.resize(frame, (int(w * f), int(h * f))) if f < 1 else frame


class _SinFuncionalidad(ProcesadorVideo):
    def respuesta(self) -> str:
        from .pipeline import AYUDA
        return AYUDA


def procesar_video(asistente, video, audio=None, texto=None, nombre_salida=None,
                   hablar: bool = True) -> ResultadoVideo:
    cfg = asistente.cfg
    texto, ri = asistente.entender(audio, texto)
    nombre = nombre_salida or f"video_{int(time.time())}"
    dir_salidas = Path(cfg.dir_salidas)
    dir_salidas.mkdir(parents=True, exist_ok=True)

    funcionalidad = asistente.registro.para(ri)
    sesion = funcionalidad.sesion_video(ri) if funcionalidad else _SinFuncionalidad()
    monitores = asistente.registro.monitores(excluir=funcionalidad.monitor_propio if funcionalidad else None)
    procesadores = [sesion, *monitores]

    lector = LectorVideo(video)                     # aplica la rotación de los metadatos del móvil
    paso = max(1, round(lector.fps / cfg.video_fps_proceso))
    ruta_mudo = dir_salidas / f"{nombre}_mudo.mp4"
    escritor = None
    t_inicio = time.perf_counter()

    n = 0
    t = 0.0
    for i, (t, frame) in enumerate(lector):
        for p in procesadores:
            p.observar(frame, t)
        if i % paso:
            continue
        n += 1
        salida = _redimensionar(frame, cfg.video_max_lado)
        for p in procesadores:
            salida = p.anotar(salida, t)
        if escritor is None:
            h, w = salida.shape[:2]
            escritor = cv2.VideoWriter(str(ruta_mudo), cv2.VideoWriter_fourcc(*"mp4v"), lector.fps / paso, (w, h))
        escritor.write(salida)
    if escritor is None:
        raise ValueError(f"No se ha podido leer ningún frame de {video}")
    escritor.release()

    # ---- Respuesta y avisos ----
    respuesta = " ".join(r for r in (p.respuesta() for p in procesadores) if r)
    avisos = sorted((a for p in procesadores for a in p.avisos), key=lambda a: a.t)

    ruta_audio, ruta_final = None, ruta_mudo
    if hablar:
        ruta_audio = tts.sintetizar(respuesta, dir_salidas / nombre)
        t_respuesta = t if sesion.respuesta_al_final else 0.0
        clips = [(t_respuesta, ruta_audio)] + _audios_avisos(avisos, dir_salidas / nombre)
        ruta_final = _mezclar(ruta_mudo, clips, dir_salidas / f"{nombre}.mp4")
    return ResultadoVideo(texto, ri, respuesta, ruta_final, ruta_audio, avisos, n,
                          time.perf_counter() - t_inicio, t)


def _audios_avisos(avisos: list[Aviso], base: Path) -> list[tuple[float, Path]]:
    """Sintetiza cada aviso hablado distinto una sola vez."""
    cache: dict[str, Path] = {}
    salida = []
    for a in avisos:
        if not a.hablar:
            continue
        if a.texto not in cache:
            cache[a.texto] = tts.sintetizar(a.texto, base.with_name(f"{base.name}_aviso{len(cache)}"))
        salida.append((a.t, cache[a.texto]))
    return salida


def montar_pista(clips: list[tuple[int, np.ndarray]], sr: int, pausa: float = 0.3) -> np.ndarray:
    """Pone cada clip (muestra de inicio, audio) en la pista.

    Como un asistente real, no habla encima de sí mismo: si aún está diciendo
    algo, el siguiente clip espera a que termine (más una pausa breve).
    """
    pista = np.zeros(0, np.float32)
    libre = 0                                   # primera muestra en la que la voz ya está callada
    for inicio, d in sorted(clips, key=lambda c: c[0]):
        inicio = max(inicio, libre)
        if inicio + len(d) > len(pista):
            pista = np.pad(pista, (0, inicio + len(d) - len(pista)))
        pista[inicio:inicio + len(d)] = d
        libre = inicio + len(d) + int(pausa * sr)
    return pista


def _mezclar(video: Path, audios: list[tuple[float, Path]], salida: Path, sr: int = 22050) -> Path:
    """Monta una pista con cada audio en su segundo (o en cuanto acabe el anterior),
    la une al vídeo y recodifica a H.264 (reproducible en el navegador y en Gradio)."""
    from .herramientas import ffmpeg as buscar_ffmpeg

    ffmpeg = buscar_ffmpeg()
    if ffmpeg is None:
        print("[Vídeo] No encuentro ffmpeg: devuelvo el vídeo sin audio.")
        return video
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for k, (t, ruta) in enumerate(audios):
            wav = Path(tmp) / f"{k}.wav"
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(ruta), "-ac", "1",
                            "-ar", str(sr), str(wav)], check=True)
            datos, _ = sf.read(str(wav), dtype="float32")
            clips.append((int(t * sr), datos))
        pista = montar_pista(clips, sr)
        ruta_pista = Path(tmp) / "pista.wav"
        sf.write(str(ruta_pista), np.clip(pista, -1.0, 1.0), sr)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-i", str(ruta_pista),
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-map", "0:v", "-map", "1:a", str(salida)], check=True)
    video.unlink(missing_ok=True)
    return salida
