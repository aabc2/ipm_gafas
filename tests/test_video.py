"""Pipeline de vídeo completo, de punta a punta, con un vídeo sintético.

No carga ningún modelo: se pregunta por la somnolencia (solo OpenCV) o algo
que el asistente no entiende, y se comprueba que el monitor de cabezadas
funciona en los dos casos. Sin voz, para no depender de internet ni de ffmpeg.
"""
from dataclasses import replace

import numpy as np
import pytest

from asistente.analisis_cabezadas import analizar
from asistente.pipeline import AYUDA, Asistente
from sintetico import CFG, cabezada, escribir_video


@pytest.fixture
def video_cabezada(tmp_path):
    return escribir_video(tmp_path / "cabezada", cabezada(2.0), 5.0)


@pytest.fixture
def asistente(tmp_path):
    return Asistente(replace(CFG, dir_salidas=tmp_path / "salidas"))


def test_pregunta_por_el_sueno(asistente, video_cabezada):
    r = asistente.procesar_video(video_cabezada, texto="Avísame si me duermo", hablar=False)
    assert r.intencion.funcionalidad == "somnolencia"
    assert "una cabezada" in r.respuesta
    assert [a.origen for a in r.avisos] == ["somnolencia"]      # sin avisos duplicados
    assert r.ruta_video.exists()


def test_monitor_activo_aunque_se_pregunte_otra_cosa(asistente, video_cabezada):
    r = asistente.procesar_video(video_cabezada, texto="Pon música", hablar=False)
    assert r.respuesta.startswith(AYUDA)
    assert "Además, he detectado 1 cabezada" in r.respuesta
    assert len(r.avisos) == 1


def test_analisis_de_cabezadas(tmp_path, video_cabezada):
    r = analizar(video_cabezada, replace(CFG, dir_salidas=tmp_path), video_salida=True)
    assert len(r.cabezadas) == 1
    assert r.max_desviacion > CFG.cabezada_umbral_grados
    assert r.ruta_grafica.exists() and r.ruta_video.exists()


def test_voces_en_cola_sin_solaparse():
    from asistente.video import montar_pista

    sr = 100
    a, b = np.full(300, 0.5, np.float32), np.full(100, -0.5, np.float32)   # 3 s y 1 s
    pista = montar_pista([(200, b), (0, a)], sr, pausa=0.5)                 # b pedido en el segundo 2
    assert np.all(pista[:300] == 0.5)                                       # a suena entera
    assert np.all(pista[300:350] == 0)                                      # pausa
    assert np.all(pista[350:450] == -0.5)                                   # b espera a que acabe a
    assert len(pista) == 450


def test_voces_separadas_suenan_en_su_segundo():
    from asistente.video import montar_pista

    pista = montar_pista([(0, np.ones(50, np.float32)), (500, np.ones(50, np.float32))], 100)
    assert pista[500] == 1 and pista[100:500].sum() == 0
