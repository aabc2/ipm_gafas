"""Línea de comandos para probar el asistente sin notebook ni interfaz.

    python -m asistente diagnostico                        # ¿está todo instalado? ¿hay GPU?
    python -m asistente intencion "¿Puedo adelantar?"      # solo el router (instantáneo)
    python -m asistente imagen foto.jpg --texto "¿Hay algún peatón?" --abrir
    python -m asistente imagen foto.jpg --audio pregunta.mp3
    python -m asistente video viaje.mp4 --texto "Resalta los coches" --abrir
    python -m asistente cabezadas cabezada.mp4 --abrir     # análisis de cabezadas (solo OpenCV)

Los resultados se guardan en outputs/ (o en --salida).
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from .config import CONFIG


def _abrir(ruta: Path | None) -> None:
    if ruta is None:
        return
    if sys.platform == "win32":
        os.startfile(ruta)                      # noqa: S606 (abre con el programa por defecto)
    else:
        import subprocess
        subprocess.run(["xdg-open" if sys.platform.startswith("linux") else "open", str(ruta)], check=False)


def _cfg(args):
    cambios = {}
    if getattr(args, "salida", None):
        cambios["dir_salidas"] = Path(args.salida)
    if getattr(args, "fps", None):
        cambios["video_fps_proceso"] = args.fps
    return replace(CONFIG, **cambios) if cambios else CONFIG


# ---------------------------------------------------------------------- #
def cmd_diagnostico(args) -> int:
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    ok = True
    for modulo in ["cv2", "numpy", "PIL", "torch", "torchvision", "ultralytics", "transformers",
                   "sentencepiece", "whisper", "gtts", "soundfile", "gradio"]:
        try:
            m = __import__(modulo)
            print(f"  [ok] {modulo} {getattr(m, '__version__', '')}")
        except Exception as e:                  # noqa: BLE001
            ok = False
            print(f"  [falta] {modulo}: {e.__class__.__name__}")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}  (CUDA {torch.version.cuda})")
        else:
            print("  GPU: no disponible, se usará la CPU (más lento)")
    except Exception:                           # noqa: BLE001
        pass
    from .herramientas import ffmpeg
    print(f"  ffmpeg: {ffmpeg() or 'NO ENCONTRADO (los vídeos saldrán sin voz y Whisper no podrá leer audios)'}")
    print(f"  Clasificador GTSRB entrenado: {'sí' if CONFIG.gtsrb_pesos.exists() else 'no (scripts/entrenar_gtsrb.py)'}")
    print(f"  Salidas en: {CONFIG.dir_salidas}")
    return 0 if ok else 1


def cmd_intencion(args) -> int:
    from .intencion import detectar_intencion

    for frase in args.frases:
        r = detectar_intencion(frase)
        objeto = f"  objeto: {r.objeto}" if r.objeto else ""
        print(f"{frase:45s} -> {r.intencion.value:22s} funcionalidad: {r.funcionalidad}{objeto}")
    return 0


def cmd_imagen(args) -> int:
    from .pipeline import Asistente

    r = Asistente(_cfg(args)).procesar(args.ruta, audio=args.audio, texto=args.texto,
                                       nombre_salida=args.nombre, hablar=not args.sin_voz)
    print(r.resumen())
    print(f"Imagen: {r.ruta_imagen}\nAudio:  {r.ruta_audio}")
    if args.abrir:
        _abrir(r.ruta_imagen)
        _abrir(r.ruta_audio)
    return 0


def cmd_video(args) -> int:
    from .pipeline import Asistente

    r = Asistente(_cfg(args)).procesar_video(args.ruta, audio=args.audio, texto=args.texto,
                                             nombre_salida=args.nombre, hablar=not args.sin_voz)
    print(r.resumen())
    print(f"Vídeo: {r.ruta_video}")
    if args.abrir:
        _abrir(r.ruta_video)
    return 0


def cmd_cabezadas(args) -> int:
    from .analisis_cabezadas import analizar

    cfg = _cfg(args)
    cambios = {k: v for k, v in (("cabezada_umbral_grados", args.umbral), ("cabezada_t_min", args.t_min),
                                 ("cabezada_t_bajada_max", args.t_bajada),
                                 ("fov_horizontal_grados", args.fov)) if v is not None}
    cfg = replace(cfg, **cambios)
    r = analizar(args.ruta, cfg, video_salida=not args.sin_video)
    print(r.resumen())
    if args.abrir:
        _abrir(r.ruta_grafica)
        _abrir(r.ruta_video)
    return 0


# ---------------------------------------------------------------------- #
def _peticion(p):
    p.add_argument("ruta", help="imagen o vídeo")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--texto", help="la pregunta escrita (sin Whisper)")
    g.add_argument("--audio", help="la pregunta grabada (.mp3, .wav, .m4a...)")
    p.add_argument("--sin-voz", action="store_true", help="no generar la respuesta hablada")
    p.add_argument("--nombre", help="nombre de los archivos de salida")
    p.add_argument("--salida", help="carpeta de salida (por defecto outputs/)")
    p.add_argument("--abrir", action="store_true", help="abrir el resultado al terminar")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):          # tildes y emojis en la consola de Windows
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m asistente", description="Asistente AR de conducción")
    sub = ap.add_subparsers(dest="comando", required=True)

    sub.add_parser("diagnostico", help="comprobar la instalación").set_defaults(f=cmd_diagnostico)

    p = sub.add_parser("intencion", help="probar solo el router con una o varias frases")
    p.add_argument("frases", nargs="+")
    p.set_defaults(f=cmd_intencion)

    p = sub.add_parser("imagen", help="pregunta sobre una imagen")
    _peticion(p)
    p.set_defaults(f=cmd_imagen)

    p = sub.add_parser("video", help="pregunta sobre un vídeo")
    _peticion(p)
    p.add_argument("--fps", type=float, help=f"frames por segundo analizados y del vídeo de salida "
                                             f"(por defecto {CONFIG.video_fps_proceso}; más = más fluido y más lento)")
    p.set_defaults(f=cmd_video)

    p = sub.add_parser("cabezadas", help="analizar las cabezadas de un vídeo (gráfica + vídeo anotado)")
    p.add_argument("ruta")
    p.add_argument("--umbral", type=float, help=f"grados (por defecto {CONFIG.cabezada_umbral_grados})")
    p.add_argument("--t-min", type=float, help=f"segundos abajo (por defecto {CONFIG.cabezada_t_min})")
    p.add_argument("--t-bajada", type=float, help=f"segundos máximos de bajada (por defecto {CONFIG.cabezada_t_bajada_max})")
    p.add_argument("--fov", type=float, help=f"campo de visión horizontal de la cámara (por defecto {CONFIG.fov_horizontal_grados})")
    p.add_argument("--sin-video", action="store_true", help="solo la gráfica, sin vídeo anotado")
    p.add_argument("--salida", help="carpeta de salida (por defecto outputs/)")
    p.add_argument("--abrir", action="store_true")
    p.set_defaults(f=cmd_cabezadas)

    args = ap.parse_args(argv)
    return args.f(args)


if __name__ == "__main__":
    raise SystemExit(main())
