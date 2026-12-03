import pytest

from asistente.intencion import Intencion, detectar_intencion

CASOS = [
    ("¿Qué significa esa señal?", Intencion.SIGNIFICADO),
    ("Explícame la señal de la derecha", Intencion.SIGNIFICADO),
    ("¿Puedo adelantar?", Intencion.ADELANTAR),
    ("¿Me puedo cambiar de carril?", Intencion.ADELANTAR),
    ("¿Puedo pisar la línea?", Intencion.ADELANTAR),
    ("¿Se puede aparcar aquí?", Intencion.APARCAR),
    ("¿Puedo estacionar en esta calle?", Intencion.APARCAR),
    ("¿Tengo prioridad?", Intencion.PRIORIDAD),
    ("¿Quién pasa primero?", Intencion.PRIORIDAD),
    ("¿A qué velocidad puedo ir?", Intencion.VELOCIDAD),
    ("¿Cuál es el límite?", Intencion.VELOCIDAD),
    ("¿Puedo entrar por esta calle?", Intencion.PASAR),
    ("Resalta los coches", Intencion.RESALTAR),
    ("Márcame los vehículos", Intencion.RESALTAR),
    ("¿A qué distancia está el coche de delante?", Intencion.DISTANCIA),
    ("¿Hay algún coche cerca?", Intencion.DISTANCIA),
    ("Pon música", Intencion.DESCONOCIDA),
]


@pytest.mark.parametrize("frase,esperada", CASOS)
def test_intencion(frase, esperada):
    assert detectar_intencion(frase).intencion == esperada
