"""Regresión con los vídeos reales del banco de pruebas (se saltan si no están).

cabezada.mp4: grabado con el móvil en la frente y TRES cabezadas (s 8, 12 y 15).
conduccion_normal.mp4: mismo montaje, mirando alrededor sin cabezadas.
Los dos se grabaron con el móvil del revés: los metadatos dicen "gira 180°",
así que también comprueban que se respeta la rotación.
"""
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from asistente.analisis_cabezadas import analizar
from asistente.herramientas import LectorVideo
from sintetico import CFG

VIDEOS = Path(__file__).resolve().parents[1] / "data" / "ejemplos" / "videos"
CABEZADA = VIDEOS / "cabezada.mp4"
NORMAL = VIDEOS / "conduccion_normal.mp4"


@pytest.mark.skipif(not CABEZADA.exists(), reason="falta data/ejemplos/videos/cabezada.mp4")
def test_video_real_con_tres_cabezadas(tmp_path):
    r = analizar(CABEZADA, replace(CFG, dir_salidas=tmp_path), video_salida=False)
    assert [round(c) for c in r.cabezadas] == [8, 12, 15]


@pytest.mark.skipif(not NORMAL.exists(), reason="falta data/ejemplos/videos/conduccion_normal.mp4")
def test_video_real_sin_cabezadas(tmp_path):
    r = analizar(NORMAL, replace(CFG, dir_salidas=tmp_path), video_salida=False)
    assert r.cabezadas == []
    assert r.max_desviacion < CFG.cabezada_umbral_grados / 2


def test_lector_aplica_la_rotacion(tmp_path):
    from sintetico import cabezada, escribir_video

    ruta = escribir_video(tmp_path / "v", cabezada(10.0), 0.5)     # 15 frames, cabeza quieta
    normal = LectorVideo(ruta)
    girado = LectorVideo(ruta)
    girado.rotacion = cv2.ROTATE_180                                # como un móvil grabado del revés
    (t0, a), (_, b) = next(iter(normal)), next(iter(girado))
    assert t0 == 0.0
    assert (cv2.rotate(a, cv2.ROTATE_180) == b).all()
