"""F2: obstáculos por geometría a partir de un mapa de profundidad sintético y TTC."""
import math

import numpy as np
import pytest

pytest.importorskip("cv2")
from asistente.config import Config  # noqa: E402
from asistente.vision.riesgo import AnalizadorRiesgo, SeguidorTTC, pasillo  # noqa: E402

W, H = 640, 360


def suelo(cfg: Config, y_horizonte: int = 160, max_m: float = 80.0) -> np.ndarray:
    """Profundidad de un suelo plano visto desde una cámara a altura H: D = H·f / (y - y0)."""
    f = (W / 2) / math.tan(math.radians(cfg.fov_horizontal_grados) / 2)
    ys = np.arange(H, dtype=np.float32)[:, None]
    prof = np.where(ys > y_horizonte, cfg.altura_camara_m * f / np.maximum(ys - y_horizonte, 1e-3), max_m)
    return np.repeat(np.minimum(prof, max_m), W, axis=1).astype(np.float32)


def test_suelo_vacio_no_es_obstaculo():
    cfg = Config()
    assert AnalizadorRiesgo(cfg).obstaculos(suelo(cfg)) == []


def test_caja_vertical_en_el_pasillo():
    cfg = Config()
    prof = suelo(cfg)
    prof[200:290, 270:370] = 8.0              # algo vertical a 8 m, delante
    obs = AnalizadorRiesgo(cfg).obstaculos(prof)
    assert obs and abs(obs[0].distancia_m - 8.0) < 1.0
    assert obs[0].nombre == "un obstáculo"


def test_lo_que_esta_fuera_del_pasillo_no_cuenta():
    cfg = Config()
    prof = suelo(cfg)
    prof[200:290, 0:80] = 8.0                 # en la acera de la izquierda
    assert AnalizadorRiesgo(cfg).obstaculos(prof) == []


def test_pasillo_es_mas_ancho_abajo():
    p = pasillo(H, W)
    assert p[int(H * 0.9)].sum() > p[int(H * 0.5)].sum() > 0


def test_ttc_de_algo_que_se_acerca():
    s = SeguidorTTC()
    ttc = None
    for k in range(8):                        # de 20 m a 13 m a 5 m/s
        _, ttc = s.actualizar(k * 0.2, 20 - 5 * k * 0.2)
    assert ttc is not None and abs(ttc - 13 / 5) < 0.3


def test_ttc_se_reinicia_con_un_salto():
    s = SeguidorTTC()
    for k in range(5):
        s.actualizar(k * 0.2, 20 - k)
    _, ttc = s.actualizar(1.0, 4.0)           # otro obstáculo, mucho más cerca
    assert ttc is None
