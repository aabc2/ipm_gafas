"""La validación de GTSRB separa señales físicas enteras (tracks), no fotos sueltas."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

_ruta = Path(__file__).resolve().parents[1] / "scripts" / "entrenar_gtsrb.py"
_spec = importlib.util.spec_from_file_location("entrenar_gtsrb", _ruta)
entrenar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(entrenar)


def _muestras(n_clases=3, n_tracks=20, fotos=30):
    return [(f"Training/{c:05d}/{t:05d}_{i:05d}.ppm", c)
            for c in range(n_clases) for t in range(n_tracks) for i in range(fotos)]


def test_ninguna_track_en_train_y_val_a_la_vez():
    m = _muestras()
    train, val = entrenar.separar_por_tracks(m)
    clave = lambda i: (m[i][1], Path(m[i][0]).name.split("_")[0])  # noqa: E731
    assert not {clave(i) for i in train} & {clave(i) for i in val}
    assert sorted(train + val) == list(range(len(m)))


def test_cada_clase_tiene_validacion_y_un_diez_por_ciento():
    m = _muestras()
    _, val = entrenar.separar_por_tracks(m)
    assert {m[i][1] for i in val} == {0, 1, 2}
    assert len(val) == 3 * 2 * 30          # 10 % de 20 tracks = 2 tracks por clase


def test_reproducible():
    m = _muestras()
    assert entrenar.separar_por_tracks(m) == entrenar.separar_por_tracks(m)
