from asistente.conocimiento.razonamiento import responder_senales, responder_vehiculos
from asistente.conocimiento.senales import EXTRA, GTSRB
from asistente.intencion import Intencion
from asistente.vision.lineas import Linea
from asistente.vision.vehiculos import Vehiculo


class S:  # SenalDetectada simplificada (sin cargar modelos)
    def __init__(self, clave, senal, conf=0.9):
        self.clave, self.senal, self.confianza = clave, senal, conf


def linea(lado, tipo, color="blanca"):
    return Linea(lado, tipo, color, 0.5, 2, (0, 0), (0, 0))


def test_adelantar_linea_continua():
    r = responder_senales(Intencion.ADELANTAR, [], [linea("izquierda", "continua")])
    assert "No puedes adelantar" in r


def test_adelantar_discontinua():
    assert "permitido" in responder_senales(Intencion.ADELANTAR, [], [linea("izquierda", "discontinua")])


def test_senal_prohibe_adelantar_aunque_sea_discontinua():
    r = responder_senales(Intencion.ADELANTAR, [S("gtsrb:9", GTSRB[9])], [linea("izquierda", "discontinua")])
    assert r.startswith("No puedes adelantar")


def test_stop_sin_prioridad():
    assert "No tienes prioridad" in responder_senales(Intencion.PRIORIDAD, [S("gtsrb:14", GTSRB[14])], [])


def test_sin_senales_prioridad_derecha():
    assert "derecha" in responder_senales(Intencion.PRIORIDAD, [], [])


def test_aparcar_prohibido():
    r = responder_senales(Intencion.APARCAR, [S("extra:no_parar", EXTRA["no_parar"][1])], [])
    assert "No puedes aparcar" in r and "Tampoco puedes parar" in r


def test_velocidad_minima_de_varias():
    r = responder_senales(Intencion.VELOCIDAD, [S("gtsrb:2", GTSRB[2]), S("gtsrb:1", GTSRB[1])], [])
    assert "30" in r


def test_vehiculos():
    vs = [Vehiculo(2, "coche", 0.9, (600, 300, 700, 400), distancia_m=8.0),
          Vehiculo(3, "moto", 0.8, (100, 300, 150, 380), distancia_m=20.0, se_acerca=True)]
    r = responder_vehiculos(Intencion.RESALTAR, vs, 1280, 10.0)
    assert "un coche" in r and "una moto" in r and "Atención" in r
    r = responder_vehiculos(Intencion.DISTANCIA, vs, 1280, 10.0)
    assert "8 metros" in r


def test_senal_camiones_turismo_puede_con_aviso():
    r = responder_senales(Intencion.ADELANTAR, [S("gtsrb:10", GTSRB[10])], [linea("izquierda", "discontinua")])
    assert "permitido" in r and "camiones" in r


def test_senal_camiones_si_conduces_camion():
    r = responder_senales(Intencion.ADELANTAR, [S("gtsrb:10", GTSRB[10])], [linea("izquierda", "discontinua")],
                          tipo_vehiculo="camion")
    assert r.startswith("No puedes adelantar")


def test_panel_rechazado_se_menciona():
    r = responder_senales(Intencion.SIGNIFICADO, [], [], otros=["un panel luminoso de información"])
    assert "panel luminoso" in r


def test_semaforo_rojo():
    from asistente.conocimiento.senales import SEMAFORO
    r = responder_senales(Intencion.PRIORIDAD, [S("semaforo:rojo", SEMAFORO["rojo"])], [])
    assert "rojo" in r and r.startswith("No tienes prioridad")
    r = responder_senales(Intencion.PASAR, [S("semaforo:verde", SEMAFORO["verde"])], [])
    assert "verde" in r
