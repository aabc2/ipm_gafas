from asistente.conocimiento.razonamiento import (responder_descripcion, responder_general, responder_senales,
                                                 responder_somnolencia, responder_vehiculos)
from asistente.vision.general import Deteccion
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


def test_peatones_en_el_conteo():
    vs = [Vehiculo(0, "peatón", 0.9, (100, 300, 140, 420), distancia_m=6.0),
          Vehiculo(0, "peatón", 0.8, (900, 300, 930, 400), distancia_m=9.0),
          Vehiculo(2, "coche", 0.9, (600, 300, 700, 400), distancia_m=20.0)]
    r = responder_vehiculos(Intencion.RESALTAR, vs, 1280, 10.0)
    assert "2 peatones" in r and "un coche" in r
    r = responder_vehiculos(Intencion.DISTANCIA, vs, 1280, 10.0)
    assert "A menos de 10 metros hay 2 peatones" in r


def test_general_buscar_y_contar():
    d = Deteccion("papelera", 0.6, (1000, 300, 1100, 400))
    assert responder_general(Intencion.BUSCAR, "papelera", [d], 1280) == "Sí, la he marcado: está a la derecha."
    assert "No encuentro «paraguas»" in responder_general(Intencion.BUSCAR, "paraguas", [], 1280)
    assert responder_general(Intencion.CONTAR, "personas", [], 1280) == "No veo ninguna."
    assert responder_general(Intencion.CONTAR, "coches", [d, d, d], 1280).startswith("Cuento 3.")


def test_general_concordancia_de_genero():
    d = Deteccion("x", 0.6, (100, 300, 200, 400))
    assert "El más claro" in responder_general(Intencion.BUSCAR, "peatón", [d, d], 1280)
    assert "La más clara" in responder_general(Intencion.BUSCAR, "papelera", [d, d], 1280)
    assert "La más clara" in responder_general(Intencion.BUSCAR, "señal", [d, d], 1280)
    assert "El más claro" in responder_general(Intencion.BUSCAR, "animal", [d, d], 1280)
    assert responder_general(Intencion.CONTAR, "motos", [], 1280) == "No veo ninguna."


def test_descripcion():
    assert responder_descripcion("Una calle con coches aparcados.") == "Veo una calle con coches aparcados."


def test_somnolencia():
    assert "No he detectado cabezadas" in responder_somnolencia([])
    assert "2 cabezadas" in responder_somnolencia([12.0, 40.0])


def test_limpiar_coletillas_de_blip():
    from asistente.traduccion import limpiar_descripcion

    assert limpiar_descripcion("a laptop computer sitting on top of a desk") == "a laptop computer on a desk"
    assert limpiar_descripcion("a man sitting on a bench") == "a man sitting on a bench"
    assert limpiar_descripcion("a city street with cars") == "a city street with cars"


def test_adelantar_sin_linea_fiable_lo_dice():
    r = responder_senales(Intencion.ADELANTAR, [], [linea("izquierda", "desconocida")])
    assert "fiabilidad" in r and "permitido" not in r


def test_panel_rechazado_se_menciona():
    r = responder_senales(Intencion.SIGNIFICADO, [], [], otros=["un panel luminoso de información"])
    assert "panel luminoso" in r


def test_semaforo_rojo_y_verde():
    from asistente.conocimiento.senales import SEMAFORO
    r = responder_senales(Intencion.PRIORIDAD, [S("semaforo:rojo", SEMAFORO["rojo"])], [])
    assert "rojo" in r and r.startswith("No tienes prioridad")
    r = responder_senales(Intencion.PASAR, [S("semaforo:verde", SEMAFORO["verde"])], [])
    assert "verde" in r


def test_velocidad_leida_por_ocr():
    from asistente.conocimiento.senales import velocidad
    r = responder_senales(Intencion.VELOCIDAD, [S("vel:40", velocidad(40))], [])
    assert "40 kilómetros" in r


def test_riesgo():
    from asistente.config import Config
    from asistente.conocimiento.razonamiento import responder_riesgo

    class O:
        def __init__(self, n, d):
            self.nombre, self.distancia_m = n, d
    cfg = Config()
    assert "despejado" in responder_riesgo([], None, cfg)
    assert responder_riesgo([O("un coche", 6)], None, cfg).startswith("Cuidado")
    assert "no hay riesgo inmediato" in responder_riesgo([O("un camión", 18)], None, cfg)
    assert "1,5 segundos" in responder_riesgo([O("un coche", 6)], 1.5, cfg, video=True)


def test_pregunta_libre():
    from asistente.conocimiento.razonamiento import responder_pregunta
    assert responder_pregunta("yes", "sí") == "Sí."
    assert responder_pregunta("no", "no") == "No."
    assert responder_pregunta("red", "rojo") == "Por lo que veo: rojo."
