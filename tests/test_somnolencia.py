"""Detector de cabezadas con vídeos sintéticos (no necesita GPU ni modelos)."""
import math

from asistente.vision.somnolencia import AVISO_CABEZADA, AVISO_REPETIDO, DetectorCabezadas
from sintetico import CFG, cabezada, frames


def _simular(angulo_en, duracion: float):
    """Devuelve (detector, alertas)."""
    d = DetectorCabezadas(CFG)
    alertas = []
    for t, frame in frames(angulo_en, duracion):
        estado = d.actualizar(frame, t)
        if estado.alerta:
            alertas.append((t, estado.alerta))
    return d, alertas


def test_cabezada_detectada():
    d, alertas = _simular(cabezada(3.0), 7.0)
    assert len(d.cabezadas) == 1
    assert 3.0 <= d.cabezadas[0] <= 3.6
    assert alertas[0][1] == AVISO_CABEZADA


def test_dos_cabezadas_aviso_fuerte():
    c1, c2 = cabezada(2.0), cabezada(6.0)
    d, alertas = _simular(lambda t: c1(t) + c2(t), 10.0)
    assert len(d.cabezadas) == 2
    assert alertas[-1][1] == AVISO_REPETIDO


def test_quieto_con_temblor_no_avisa():
    d, alertas = _simular(lambda t: 2.0 + 1.5 * math.sin(2 * math.pi * 1.5 * t), 6.0)
    assert d.cabezadas == [] and alertas == []


def test_bajada_lenta_no_es_cabezada():
    # Una cuesta o mirar abajo poco a poco: 15 grados en 8 segundos
    d, alertas = _simular(lambda t: min(15.0, 15.0 * t / 8.0), 10.0)
    assert d.cabezadas == [] and alertas == []


def test_cabezada_pequena_no_avisa():
    d, _ = _simular(cabezada(2.0, grados=8.0), 5.0)
    assert d.cabezadas == []
