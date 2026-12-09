"""Utilidades compartidas: leer vídeos, localizar ffmpeg, decodificar audio
y preparar transformers.

ffmpeg se busca primero en el PATH y, si no está, se usa el que trae el
paquete `imageio-ffmpeg` (un ejecutable propio, sin instalar nada en el
sistema). Así funciona igual en Windows, WSL y Colab.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

@lru_cache(maxsize=1)
def preparar_transformers() -> None:
    """Llamar antes de importar `transformers`.

    Desde la versión 5, transformers intenta "kernelizar" cada modelo al
    cargarlo: descarga capas optimizadas del Hub con el paquete `kernels`.
    No lo necesitamos (nuestros modelos son pequeños) y en algunos Windows
    (Control inteligente de aplicaciones) la DLL sin firmar de `kernels` está
    bloqueada, así que cualquier modelo fallaría. Se desactiva con su variable
    de entorno y, si además la DLL no carga, se marca `kernels` como ausente.
    """
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    if "kernels" in sys.modules or importlib.util.find_spec("kernels") is None:
        return
    try:
        import kernels  # noqa: F401
    except (ImportError, OSError):
        sys.modules["kernels"] = None           # find_spec("kernels") pasa a devolver None


_ROTACIONES = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class LectorVideo:
    """Lee un vídeo frame a frame con su segundo, ya bien orientado.

    Los móviles guardan el vídeo tal cual sale del sensor y apuntan en los
    metadatos cuánto hay que girarlo (por ejemplo, 180° si se grabó con el
    móvil del revés). Los reproductores lo giran solos, pero OpenCV no
    siempre: aquí se aplica ese giro para que todo el asistente vea el vídeo
    como lo ve una persona.
    """

    def __init__(self, ruta: str | Path):
        self.ruta = Path(ruta)
        self._cap = cv2.VideoCapture(str(self.ruta))
        if not self._cap.isOpened():
            raise FileNotFoundError(self.ruta)
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        # Si OpenCV puede girar solo, que lo haga; si no, se gira a mano.
        self._cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        auto = self._cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) == 1
        grados = int(self._cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
        self.rotacion = None if auto else _ROTACIONES.get(grados)

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        i = 0
        try:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    break
                if self.rotacion is not None:
                    frame = cv2.rotate(frame, self.rotacion)
                yield i / self.fps, frame
                i += 1
        finally:
            self._cap.release()


@lru_cache(maxsize=1)
def ffmpeg() -> str | None:
    """Ruta al ejecutable de ffmpeg, o None si no hay ninguno."""
    ruta = shutil.which("ffmpeg")
    if ruta:
        return ruta
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                      # noqa: BLE001 (no instalado o sin binario)
        return None


def cargar_audio(ruta: str, sr: int = 16000) -> np.ndarray:
    """Decodifica cualquier audio (mp3, wav, m4a, ogg...) a float32 mono a `sr` Hz.

    Whisper lo hace llamando a `ffmpeg` por su nombre; lo hacemos nosotros
    para poder usar el ffmpeg de imageio-ffmpeg cuando no está en el PATH.
    """
    exe = ffmpeg()
    if exe is None:
        raise RuntimeError("No encuentro ffmpeg: instala el paquete imageio-ffmpeg o añade ffmpeg al PATH")
    salida = subprocess.run([exe, "-nostdin", "-loglevel", "error", "-i", str(ruta), "-f", "f32le",
                             "-ac", "1", "-ar", str(sr), "-"], capture_output=True, check=True)
    return np.frombuffer(salida.stdout, np.float32).copy()
