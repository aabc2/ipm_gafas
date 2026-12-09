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
    from .herramientas import cargar_audio

    modelo = _modelo(CONFIG.whisper_modelo, CONFIG.device)
    resultado = modelo.transcribe(
        cargar_audio(str(ruta_audio)),          # audio ya decodificado a 16 kHz (lo que espera Whisper)
        language=CONFIG.idioma,
        fp16=CONFIG.device == "cuda",
    )
    return resultado["text"].strip()
