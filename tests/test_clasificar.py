"""Lógica de clasificación de señales con modelos FALSOS (sin descargar nada):
rechazo de señales informativas, validación cruzada por familia y OCR."""
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from asistente.conocimiento.senales import EXTRA, FAMILIAS, PROMPTS_RECHAZO  # noqa: E402
from asistente.vision import senales as vs  # noqa: E402

N_TIPO = len(EXTRA) + len(FAMILIAS) + len(PROMPTS_RECHAZO)
D = N_TIPO + 43


def idx_familia(nombre):
    return len(EXTRA) + list(FAMILIAS).index(nombre)


def idx_rechazo(prompt_inicio):
    return len(EXTRA) + len(FAMILIAS) + next(i for i, p in enumerate(PROMPTS_RECHAZO) if p.startswith(prompt_inicio))


class ResNetFalsa(torch.nn.Module):
    def __init__(self, clase, conf):
        super().__init__()
        self.clase, self.conf = clase, conf

    def forward(self, x):
        p = torch.full((1, 43), (1 - self.conf) / 42)
        p[0, self.clase] = self.conf
        return p.log()


def detector(tipo: int, clase43: int, resnet=None, ocr=None):
    d = vs.DetectorSenales()
    emb = torch.zeros(1, D)
    emb[0, tipo] = 1.0
    emb[0, N_TIPO + clase43] = 1.0
    emb = emb / emb.norm()
    d.__dict__["clip"] = {"tipo": torch.eye(D)[:N_TIPO], "gtsrb": torch.eye(D)[N_TIPO:]}
    d._clip_imagen = lambda recorte: emb
    d.__dict__["gtsrb"] = (resnet, 64) if resnet else None
    d.leer_velocidad = lambda recorte: ocr
    return d


RECORTE = Image.new("RGB", (64, 64), (0, 0, 255))


def test_senal_informativa_azul_se_rechaza_y_se_recuerda():
    d = detector(idx_rechazo("a blue rectangular information"), 29, ResNetFalsa(29, 0.9))
    assert d.clasificar(RECORTE) is None
    assert d.rechazados == ["una señal informativa azul"]


def test_validacion_cruzada_descarta_si_se_contradicen():
    # La ResNet dice "ciclistas" (triángulo) pero CLIP ve una señal azul redonda con flecha
    # La ResNet dice "ciclistas" (triángulo) pero CLIP ve una señal azul redonda con flecha:
    # los dos modelos se contradicen y la señal no se da por buena
    d = detector(idx_familia("obligacion"), 33, ResNetFalsa(29, 0.9))
    t = {}
    assert d.clasificar(RECORTE, t) is None
    assert "contradicción" in t["validacion"]


def test_sin_contradiccion_se_respeta_la_resnet():
    d = detector(idx_familia("obligacion"), 35, ResNetFalsa(33, 0.9))
    assert d.clasificar(RECORTE)[0] == "gtsrb:33"


def test_velocidad_leida_por_ocr():
    d = detector(idx_familia("velocidad"), 3, ResNetFalsa(3, 0.94), ocr=40)
    clave, senal, _, fuente = d.clasificar(RECORTE)
    assert clave == "vel:40" and senal.velocidad_max == 40 and fuente.endswith("+ocr")


def test_resnet_que_duda_no_se_sustituye_por_clip():
    # Por debajo de conf_min_gtsrb la señal se descarta (CLIP solo acierta el 27,5 % en GTSRB)
    d = detector(idx_familia("obligacion"), 33, ResNetFalsa(33, 0.6))
    assert d.clasificar(RECORTE) is None


def test_velocidad_que_no_esta_en_gtsrb_con_resnet_dudosa():
    # Un 90: la ResNet duda, pero CLIP ve un límite de velocidad y el OCR lee el número
    d = detector(idx_familia("velocidad"), 5, ResNetFalsa(5, 0.5), ocr=90)
    clave, senal, _, fuente = d.clasificar(RECORTE)
    assert clave == "vel:90" and senal.velocidad_max == 90 and fuente == "clip+ocr"
