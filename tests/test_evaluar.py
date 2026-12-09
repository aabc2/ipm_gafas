"""Criterio de «respuesta correcta» del banco de pruebas (scripts/evaluar.py)."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("pandas")
_ruta = Path(__file__).resolve().parents[1] / "scripts" / "evaluar.py"
_spec = importlib.util.spec_from_file_location("evaluar", _ruta)
evaluar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluar)


@pytest.mark.parametrize("texto,numero", [
    ("Cuento 48. Las he marcado en la imagen.", 48),
    ("Cuento una: en el centro. La he marcado.", 1),
    ("El coche más cercano delante está a unos 8 metros.", 8),
    ("No veo ninguna.", None),
])
def test_numero_de_la_respuesta(texto, numero):
    assert evaluar.numero_respuesta(texto) == numero


def test_cuento_2_y_cuento_20_ya_no_aprueban_igual():
    # Antes bastaba con que apareciera «cuento»
    assert evaluar.respuesta_correcta("Cuento 20.", "cuento", "40-150") is False
    assert evaluar.respuesta_correcta("Cuento 2.", "cuento", "40-150") is False
    assert evaluar.respuesta_correcta("Cuento 48.", "cuento", "40-150") is True


@pytest.mark.parametrize("valor,ref,ok", [(5, "5", True), (5, "4-6", True), (7, "4-6", False),
                                          (18, "20±4", True), (25, "20±4", False), (None, "1", False)])
def test_en_rango(valor, ref, ok):
    assert evaluar.en_rango(valor, ref) is ok


def test_sin_referencia_solo_mira_las_palabras():
    assert evaluar.respuesta_correcta("No distingo la línea", "no distingo", "") is True
    assert evaluar.respuesta_correcta("Algo", "", "") is None
