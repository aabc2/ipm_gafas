"""Funcionalidad 4: detector de somnolencia por cabezadas.

Idea: las gafas van en la cabeza del conductor. Mientras conduce despierto,
la cámara apunta más o menos a la misma altura (la carretera). Si da una
cabezada, la cámara apunta DE GOLPE hacia abajo y toda la escena se desplaza
hacia ARRIBA en la imagen.

Unas gafas reales lo medirían con su IMU (giroscopio). Aquí lo estimamos a
partir del propio vídeo:

1. Desplazamiento vertical global entre dos frames seguidos con correlación
   de fase (cv2.phaseCorrelate): busca la traslación que mejor alinea los dos
   frames en el dominio de Fourier. Al avanzar el coche la escena se "abre"
   desde el centro (no se traslada), así que la traslación global que queda
   se debe sobre todo al giro de la cabeza.
2. Se acumula -> "inclinación" relativa de la mirada en píxeles -> grados con
   la focal (la misma que usa el modelo pinhole de distancias).
3. Mirada normal = media móvil lenta (EMA de ~4 s). Absorbe cuestas, baches y
   la deriva que acumula el método.
4. CABEZADA = la mirada baja más de `cabezada_umbral_grados` respecto a lo
   normal, lo hace deprisa (en menos de `cabezada_t_bajada_max` s) y se queda
   abajo al menos `cabezada_t_min` s. Una bajada lenta (una cuesta) no cuenta.
5. Varias cabezadas en `somnolencia_ventana` s = aviso más fuerte.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import CONFIG, Config
from . import dibujo

AVISO_CABEZADA = "¡Cuidado! Has bajado la cabeza de golpe. ¿Te estás durmiendo?"
AVISO_REPETIDO = "Varias cabezadas seguidas. Para a descansar en cuanto puedas."
AVISO_SIGUE = "¡Despierta! Sigues con la cabeza abajo."
REPETIR_AVISO_S = 3.0      # si la cabeza sigue abajo, se repite el aviso cada 3 s
MAX_CONGELADA_S = 10.0     # tras 10 s abajo, la mirada normal vuelve a adaptarse (por si el método ha derivado)


@dataclass
class EstadoSomnolencia:
    t: float
    desviacion_grados: float = 0.0       # > 0: mirando más abajo de lo normal
    alerta: str | None = None            # texto del aviso si en ESTE frame empieza una cabezada
    alerta_activa: bool = False          # la cabeza sigue abajo después de una cabezada
    cabezadas: list[float] = field(default_factory=list)


class MonitorSomnolencia:
    """Se le pasan los frames de un vídeo en orden (con su segundo `t`)."""

    def __init__(self, cfg: Config = CONFIG):
        self.cfg = cfg
        self._prev: np.ndarray | None = None
        self._ventana = None
        self._focal = 1.0
        self._t_prev = 0.0
        self.inclinacion = 0.0          # grados acumulados (positivo = hacia abajo)
        self.base = 0.0                 # mirada "normal"
        self._t_normal = 0.0            # última vez que la mirada estaba cerca de lo normal
        self._t_inicio_bajada: float | None = None
        self._rapida = False
        self._en_cabezada = False
        self._t_ultimo_aviso = 0.0
        self.cabezadas: list[float] = []

    def _preparar(self, frame: np.ndarray) -> np.ndarray:
        w = self.cfg.somnolencia_ancho_px
        h = max(16, round(frame.shape[0] * w / frame.shape[1]))
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        peq = cv2.resize(gris, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._ventana is None:
            # Ventana de Hanning: evita que los bordes de la imagen dominen la correlación.
            self._ventana = cv2.createHanningWindow((w, h), cv2.CV_32F)
            self._focal = (w / 2) / math.tan(math.radians(self.cfg.fov_horizontal_grados) / 2)
        return peq

    def actualizar(self, frame: np.ndarray, t: float) -> EstadoSomnolencia:
        cfg = self.cfg
        actual = self._preparar(frame)
        if self._prev is None:
            self._prev, self._t_prev, self._t_normal = actual, t, t
            return EstadoSomnolencia(t, cabezadas=list(self.cabezadas))

        (_, dy), respuesta = cv2.phaseCorrelate(self._prev, actual, self._ventana)
        self._prev = actual
        dt = max(1e-3, t - self._t_prev)
        self._t_prev = t
        if respuesta < 0.02:       # frames sin textura o borrosos: medida poco fiable
            dy = 0.0
        # Contenido que SUBE en la imagen (dy < 0) = la cámara apunta más abajo.
        self.inclinacion += math.degrees(math.atan(-dy / self._focal))

        desviacion = self.inclinacion - self.base
        umbral = cfg.cabezada_umbral_grados
        estado = EstadoSomnolencia(t, desviacion)

        if desviacion < 0.3 * umbral:
            self._t_normal = t
        if desviacion >= umbral:
            if self._t_inicio_bajada is None:
                self._t_inicio_bajada = t
                # ¿Ha bajado deprisa (cabezada) o poco a poco (cuesta)?
                self._rapida = (t - self._t_normal) <= cfg.cabezada_t_bajada_max
            if (self._rapida and not self._en_cabezada
                    and t - self._t_inicio_bajada >= cfg.cabezada_t_min):
                self._en_cabezada = True
                self._t_ultimo_aviso = t
                self.cabezadas.append(self._t_inicio_bajada)
                recientes = [c for c in self.cabezadas if t - c <= cfg.somnolencia_ventana]
                estado.alerta = AVISO_REPETIDO if len(recientes) >= 2 else AVISO_CABEZADA
            elif self._en_cabezada and t - self._t_ultimo_aviso >= REPETIR_AVISO_S:
                self._t_ultimo_aviso = t
                estado.alerta = AVISO_SIGUE
            if t - self._t_inicio_bajada > MAX_CONGELADA_S:
                self._rapida = False
        elif desviacion < 0.5 * umbral:
            self._t_inicio_bajada = None
            self._en_cabezada = False
            self._rapida = False

        # La mirada "normal" se adapta despacio, salvo durante una bajada brusca
        # (si no, la propia cabezada se acabaría tomando como normal).
        if not self._rapida:
            alpha = min(1.0, dt / cfg.somnolencia_tau_base)
            self.base += alpha * (self.inclinacion - self.base)

        estado.alerta_activa = self._en_cabezada
        estado.cabezadas = list(self.cabezadas)
        return estado


def dibujar_indicador(img: np.ndarray, estado: EstadoSomnolencia, cfg: Config = CONFIG) -> np.ndarray:
    """Barra vertical a la derecha: cuánto ha bajado la mirada respecto a lo normal."""
    salida = img.copy()
    h, w = img.shape[:2]
    x0, x1 = w - 40, w - 20
    y0, y1 = int(h * 0.25), int(h * 0.75)
    cv2.rectangle(salida, (x0, y0), (x1, y1), dibujo.BLANCO, 2)
    max_grados = 2 * cfg.cabezada_umbral_grados
    frac = float(np.clip(estado.desviacion_grados / max_grados, 0, 1))
    color = dibujo.ROJO if estado.desviacion_grados >= cfg.cabezada_umbral_grados else dibujo.VERDE
    cv2.rectangle(salida, (x0 + 3, y0 + 3), (x1 - 3, y0 + 3 + int(frac * (y1 - y0 - 6))), color, -1)
    y_umbral = y0 + (y1 - y0) // 2
    cv2.line(salida, (x0 - 6, y_umbral), (x1 + 6, y_umbral), dibujo.AMARILLO, 2)
    return dibujo.texto(salida, "mirada", (x0 - 30, y1 + 8), tam=max(12, w // 80))
