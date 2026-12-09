"""Análisis de cabezadas de un vídeo, para probar y calibrar el detector.

Recorre TODOS los frames con la misma vigilancia que usa el asistente y guarda:
- una gráfica de cuánto baja la mirada respecto a lo normal a lo largo del
  vídeo, con el umbral y las cabezadas detectadas (útil para la memoria);
- el vídeo anotado con el indicador de la mirada y los avisos (sin voz).

Solo necesita OpenCV, NumPy y Matplotlib: no carga ningún modelo.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .config import Config
from .funcionalidades.somnolencia import VigilanciaSueno
from .herramientas import LectorVideo


@dataclass
class AnalisisCabezadas:
    video: Path
    duracion: float
    fps: float
    cabezadas: list[float]
    avisos: list
    max_desviacion: float
    segundos_proceso: float
    ruta_grafica: Path
    ruta_video: Path | None = None
    tiempos: list[float] = field(default_factory=list, repr=False)
    desviaciones: list[float] = field(default_factory=list, repr=False)

    def resumen(self) -> str:
        avisos = "\n".join(f"  {a.t:5.1f}s  {a.texto}" for a in self.avisos) or "  (ninguno)"
        return (f"Vídeo: {self.video.name}  ({self.duracion:.1f}s a {self.fps:.0f} fps, "
                f"analizado en {self.segundos_proceso:.1f}s)\n"
                f"Cabezadas detectadas: {len(self.cabezadas)}  "
                f"{[round(c, 1) for c in self.cabezadas]}\n"
                f"Máxima bajada de la mirada respecto a lo normal: {self.max_desviacion:.1f}°\n"
                f"Avisos:\n{avisos}\n"
                f"Gráfica: {self.ruta_grafica}\n"
                f"Vídeo anotado: {self.ruta_video or '(no generado)'}")


def analizar(ruta: str | Path, cfg: Config, video_salida: bool = True) -> AnalisisCabezadas:
    ruta = Path(ruta)
    lector = LectorVideo(ruta)                      # aplica la rotación de los metadatos del móvil
    fps = lector.fps
    salida_dir = Path(cfg.dir_salidas)
    salida_dir.mkdir(parents=True, exist_ok=True)
    ruta_video = salida_dir / f"{ruta.stem}_cabezadas.mp4" if video_salida else None

    vigilancia = VigilanciaSueno(cfg, primer_plano=True)
    escritor = None
    tiempos, desviaciones = [], []
    t0 = time.perf_counter()
    t = 0.0
    for t, frame in lector:
        vigilancia.observar(frame, t)
        tiempos.append(t)
        desviaciones.append(vigilancia.estado.desviacion_grados)
        if ruta_video is not None:
            h, w = frame.shape[:2]
            f = min(1.0, cfg.video_max_lado / max(h, w))
            peq = cv2.resize(frame, (int(w * f), int(h * f))) if f < 1 else frame
            anotado = vigilancia.anotar(peq, t)
            if escritor is None:
                escritor = cv2.VideoWriter(str(ruta_video), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                           (anotado.shape[1], anotado.shape[0]))
            escritor.write(anotado)
    if escritor is not None:
        escritor.release()
    if not tiempos:
        raise ValueError(f"No se ha podido leer ningún frame de {ruta}")

    r = AnalisisCabezadas(ruta, t, fps, list(vigilancia.detector.cabezadas), vigilancia.avisos,
                          max(desviaciones), time.perf_counter() - t0,
                          salida_dir / f"{ruta.stem}_cabezadas.png", ruta_video, tiempos, desviaciones)
    _grafica(r, cfg)
    return r


def _grafica(r: AnalisisCabezadas, cfg: Config) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(r.tiempos, r.desviaciones, color="#1f4e79", lw=1.6, label="bajada de la mirada respecto a lo normal")
    ax.axhline(cfg.cabezada_umbral_grados, color="#c0392b", ls="--", lw=1.2,
               label=f"umbral ({cfg.cabezada_umbral_grados:.0f}°)")
    for k, c in enumerate(r.cabezadas):
        ax.axvspan(c, c + cfg.cabezada_t_min, color="#c0392b", alpha=0.18,
                   label="cabezada detectada" if k == 0 else None)
    ax.set_xlabel("segundos")
    ax.set_ylabel("grados hacia abajo")
    ax.set_title(f"{r.video.name}: {len(r.cabezadas)} cabezada(s)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(r.ruta_grafica, dpi=120)
    plt.close(fig)
