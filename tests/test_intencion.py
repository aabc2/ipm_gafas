import pytest

from asistente.intencion import Intencion, detectar_intencion, extraer_objeto

CASOS = [
    # F2: riesgo de colisión
    ("¿Voy a chocar?", Intencion.RIESGO),
    ("¿Hay algo delante?", Intencion.RIESGO),
    ("¿Puedo frenar a tiempo?", Intencion.RIESGO),
    ("¿Hay un obstáculo en la carretera?", Intencion.RIESGO),
    # F3: preguntas libres
    ("¿De qué color es el coche?", Intencion.PREGUNTA),
    ("¿Es de día o de noche?", Intencion.PREGUNTA),
    ("¿Está lloviendo?", Intencion.PREGUNTA),
    ("¿Quién va en la moto?", Intencion.PREGUNTA),
    ("¿Cuántas ventanas tiene el edificio grande?", Intencion.CONTAR),
    # F1: semáforos
    ("¿El semáforo está en verde?", Intencion.PASAR),
    ("¿Qué significa esa señal?", Intencion.SIGNIFICADO),
    ("Explícame la señal de la derecha", Intencion.SIGNIFICADO),
    ("¿Hay una señal de stop cerca?", Intencion.SIGNIFICADO),     # "cerca" sin vehículos no es distancia
    ("¿Puedo adelantar?", Intencion.ADELANTAR),
    ("¿Me puedo cambiar de carril?", Intencion.ADELANTAR),
    ("¿Puedo pisar la línea?", Intencion.ADELANTAR),
    ("¿La línea es continua?", Intencion.ADELANTAR),
    ("¿Es discontinua la línea de la izquierda?", Intencion.ADELANTAR),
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
    ("¿Hay alguien cerca?", Intencion.DISTANCIA),
    # Funcionalidad 3: cualquier objeto y escena
    ("¿Hay algún peatón?", Intencion.BUSCAR),
    ("Márcame la papelera", Intencion.BUSCAR),
    ("¿Dónde está la bicicleta?", Intencion.BUSCAR),
    ("Busca un perro en el parque", Intencion.BUSCAR),
    ("¿Cuántas personas hay?", Intencion.CONTAR),
    ("¿Cuántos coches hay en la calle?", Intencion.CONTAR),
    # Reformulaciones que alguien diría en la demo
    ("¿Puedes contar las personas?", Intencion.CONTAR),
    ("Cuenta los coches", Intencion.CONTAR),
    ("Dime cuántos coches hay", Intencion.CONTAR),
    ("¿Me puedes contar cuántas personas hay?", Intencion.CONTAR),
    ("¿Ves una bicicleta?", Intencion.BUSCAR),
    ("¿Ves algún perro?", Intencion.BUSCAR),
    ("¿Puedes ver alguna papelera?", Intencion.BUSCAR),
    ("Cuéntame qué significa esa señal", Intencion.SIGNIFICADO),
    ("¿Qué ves?", Intencion.DESCRIBIR),
    ("¿Qué tengo delante?", Intencion.DESCRIBIR),
    ("Describe la escena", Intencion.DESCRIBIR),
    # Funcionalidad 4: somnolencia
    ("¿Me estoy durmiendo?", Intencion.SOMNOLENCIA),
    ("Avísame si me duermo", Intencion.SOMNOLENCIA),
    ("Tengo sueño, vigílame", Intencion.SOMNOLENCIA),
    ("Pon música", Intencion.DESCONOCIDA),
]


@pytest.mark.parametrize("frase,esperada", CASOS)
def test_intencion(frase, esperada):
    assert detectar_intencion(frase).intencion == esperada


OBJETOS = [
    ("Márcame la papelera", "papelera"),
    ("¿Hay algún peatón?", "peatón"),
    ("¿Dónde está la bicicleta roja?", "bicicleta roja"),
    ("Busca un perro en el parque", "perro"),
    ("¿Cuántas personas hay?", "personas"),
    ("¿Cuántos coches hay en la calle?", "coches"),
    ("¿Puedes contar las personas?", "personas"),
    ("Cuenta los coches", "coches"),
    ("Dime cuántos coches hay", "coches"),
    ("¿Me puedes contar cuántas personas hay?", "personas"),
    ("¿Ves una bicicleta?", "bicicleta"),
    ("¿Ves algún perro?", "perro"),
    ("¿Puedes ver alguna papelera?", "papelera"),
]


@pytest.mark.parametrize("frase,objeto", OBJETOS)
def test_objeto_de_la_peticion(frase, objeto):
    assert detectar_intencion(frase).objeto == objeto


def test_extraer_objeto_con_tildes_y_enie():
    # "Señálame" se reconoce aunque lleve tilde, y la ñ del objeto se conserva
    assert extraer_objeto("Señálame la señal de stop") == "señal de stop"
