"""Voz -> texto con Whisper (encoder-decoder sobre espectrogramas log-Mel)."""
from __future__ import annotations

from functools import lru_cache

from .config import CONFIG


@lru_cache(maxsize=1)
def _modelo(nombre: str, device: str):
    import whisper

    return whisper.load_model(nombre, device=device)


def transcribir(ruta_audio: str) -> str:
    """Devuelve el texto de la petición hablada (forzando español)."""
    modelo = _modelo(CONFIG.whisper_modelo, CONFIG.device)
    resultado = modelo.transcribe(
        str(ruta_audio),
        language=CONFIG.idioma,
        fp16=CONFIG.device == "cuda",
    )
    return resultado["text"].strip()
