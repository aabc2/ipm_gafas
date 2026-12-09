"""El registro de funcionalidades está completo y carga solo lo necesario."""
import sys

from asistente.config import Config
from asistente.funcionalidades import FUNCIONALIDADES, MONITORES, Registro
from asistente.intencion import FUNCIONALIDAD, Intencion


def test_toda_intencion_tiene_funcionalidad():
    for intencion in Intencion:
        if intencion != Intencion.DESCONOCIDA:
            assert FUNCIONALIDAD[intencion] in FUNCIONALIDADES, intencion


def test_somnolencia_no_carga_modelos():
    r = Registro(Config(device="cpu"))
    f = r.funcionalidad("somnolencia")
    assert f is not None and f.clave == "somnolencia"
    assert "ultralytics" not in sys.modules and "transformers" not in sys.modules


def test_monitores():
    r = Registro(Config(device="cpu"))
    assert len(r.monitores()) == len(MONITORES)
    assert r.monitores(excluir="somnolencia") == []
    assert r.funcionalidad(None) is None and r.funcionalidad("no_existe") is None
