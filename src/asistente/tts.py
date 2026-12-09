"""Texto -> voz.

- gTTS: muy sencillo, buena calidad, necesita internet.
- MMS (facebook/mms-tts-spa): funciona sin conexión, modelo VITS de Meta.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .config import CONFIG


def sintetizar(texto: str, ruta_salida: str | Path) -> Path:
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    if CONFIG.tts_motor == "mms":
        return _mms(texto, ruta_salida.with_suffix(".wav"))
    try:
        return _gtts(texto, ruta_salida.with_suffix(".mp3"))
    except Exception as e:  # sin internet -> plan B offline
        print(f"[TTS] gTTS falló ({e}); uso MMS offline.")
        return _mms(texto, ruta_salida.with_suffix(".wav"))


def _gtts(texto: str, ruta: Path) -> Path:
    from gtts import gTTS

    gTTS(texto, lang="es").save(str(ruta))
    return ruta


@lru_cache(maxsize=1)
def _modelo_mms():
    from .herramientas import preparar_transformers
    preparar_transformers()
    from transformers import AutoTokenizer, VitsModel

    nombre = "facebook/mms-tts-spa"
    return AutoTokenizer.from_pretrained(nombre), VitsModel.from_pretrained(nombre)


def _mms(texto: str, ruta: Path) -> Path:
    import soundfile as sf
    import torch

    tokenizer, modelo = _modelo_mms()
    with torch.no_grad():
        audio = modelo(**tokenizer(texto, return_tensors="pt")).waveform[0].numpy()
    sf.write(str(ruta), audio, modelo.config.sampling_rate)
    return ruta
