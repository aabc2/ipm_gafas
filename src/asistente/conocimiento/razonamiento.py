"""Razonamiento: combina lo que se ha visto (señales, líneas, vehículos) con la
intención del usuario para generar la respuesta hablada.

Son reglas explícitas a propósito: así cada respuesta se puede justificar
("no puedes adelantar porque la línea izquierda es continua"). Principio de
diseño: el asistente INFORMA y AYUDA, la decisión final es del conductor.
"""
from __future__ import annotations

from ..intencion import Intencion
from .senales import SOLO_CAMIONES


PLURAL = {"coche": "coches", "camión": "camiones", "autobús": "autobuses",
          "moto": "motos", "bicicleta": "bicicletas"}
FEMENINO = {"moto", "bicicleta"}


def _un(nombre: str) -> str:
    return ("una " if nombre in FEMENINO else "un ") + nombre


def _el(nombre: str) -> str:
    return ("la " if nombre in FEMENINO else "el ") + nombre


def _nombre(s) -> str:
    return s.senal.nombre.split(" (")[0].lower()


def _lista(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " y " + items[-1]


def _unicas(senales):
    """Quita duplicados (misma señal vista varias veces), con la más confiada."""
    mejor = {}
    for s in senales:
        if s.clave not in mejor or s.confianza > mejor[s.clave].confianza:
            mejor[s.clave] = s
    return sorted(mejor.values(), key=lambda s: -s.confianza)


# ------------------------------------------------------------------------ #
#  Funcionalidad 1: señales + "¿puedo...?"
# ------------------------------------------------------------------------ #
def responder_senales(intencion: Intencion, senales, lineas, tipo_vehiculo: str = "turismo",
                      otros: list[str] | None = None) -> str:
    """tipo_vehiculo: "turismo" o "camion" (hay señales que solo afectan a camiones).
    otros: cosas vistas que no son señales (p. ej. "un panel luminoso de información")."""
    senales = _unicas(senales)
    linea_izq = next((l for l in lineas if l.lado == "izquierda"), None)
    camion = tipo_vehiculo == "camion"

    def solo_camiones(accion):
        return [s for s in senales if SOLO_CAMIONES.get(s.clave) == accion]

    if intencion == Intencion.SIGNIFICADO:
        if not senales:
            otros_unicos = list(dict.fromkeys(otros or []))
            if otros_unicos:
                return (f"No veo ninguna señal de tráfico que conozca. Veo {otros_unicos[0]}, "
                        "pero todavía no sé leer su contenido.")
            return "No veo ninguna señal de tráfico."
        partes = [f"{_nombre(s).capitalize()}: {s.senal.explicacion}" for s in senales[:3]]
        return " ".join(partes)

    if intencion == Intencion.ADELANTAR:
        prohibe = [s for s in senales if s.senal.adelantar is False]
        if camion:
            prohibe += solo_camiones("adelantar")
        if prohibe:
            return f"No puedes adelantar: hay una señal de {_nombre(prohibe[0])}."
        nota = (" Ojo: hay una señal que prohíbe adelantar a los camiones; si conduces uno, no puedes."
                if solo_camiones("adelantar") else "")
        return _adelantar(senales, linea_izq) + nota

    return _responder_resto(intencion, senales, lineas, camion, solo_camiones)


def _adelantar(senales, linea_izq) -> str:
    if linea_izq and linea_izq.tipo == "continua":
        return "No puedes adelantar ni cambiar de carril: la línea de la izquierda es continua."
    if linea_izq and linea_izq.tipo == "discontinua":
        fin = " Además, ha terminado la prohibición de adelantar." if any(s.senal.adelantar for s in senales) else ""
        return ("La línea de la izquierda es discontinua, así que está permitido adelantar." + fin +
                " Comprueba antes que no viene nadie y que tienes visibilidad.")
    return ("No veo bien la línea de la izquierda ni señales que lo prohíban. "
            "No puedo asegurarte si se puede adelantar, compruébalo tú.")


def _responder_resto(intencion, senales, lineas, camion, solo_camiones) -> str:
    if intencion == Intencion.APARCAR:
        no = [s for s in senales if s.senal.aparcar is False]
        si = [s for s in senales if s.senal.aparcar is True]
        if no:
            s = no[0]
            extra = " Tampoco puedes parar." if s.senal.parar is False else " Sí puedes parar un momento."
            return f"No puedes aparcar aquí: hay una señal de {_nombre(s)}.{extra}"
        if si:
            return "Sí, hay una señal de zona de aparcamiento."
        amarillas = [l for l in lineas if l.color == "amarilla"]
        if amarillas:
            return "Veo una línea amarilla en el borde: normalmente indica que no se puede aparcar."
        return ("No veo ninguna señal que prohíba aparcar. Comprueba también las marcas "
                "del bordillo y que no estés en un vado o paso de peatones.")

    if intencion == Intencion.PRIORIDAD:
        for s in senales:
            if s.senal.prioridad is False:
                return f"No tienes prioridad: {s.senal.explicacion}"
        for s in senales:
            if s.senal.prioridad is True:
                return f"Sí: {s.senal.explicacion}"
        if any(s.clave == "gtsrb:26" for s in senales):
            return "Hay un semáforo más adelante: la prioridad la marca el semáforo."
        return ("No veo señales de prioridad. Si es un cruce sin señalizar, "
                "tienen prioridad los vehículos que vienen por tu derecha.")

    if intencion == Intencion.PASAR:
        no = [s for s in senales if s.senal.pasar is False]
        if camion:
            no += solo_camiones("pasar")
        if no:
            if no[0].clave in SOLO_CAMIONES:
                return "No puedes pasar: está prohibido el paso a camiones."
            return f"No puedes pasar: {no[0].senal.explicacion}"
        obligatorias = [s for s in senales if s.senal.pasar is True]
        if obligatorias:
            return obligatorias[0].senal.explicacion
        return "No veo ninguna señal que te prohíba pasar."

    if intencion == Intencion.VELOCIDAD:
        vel = [s for s in senales if s.senal.velocidad_max]
        if vel:
            v = min(s.senal.velocidad_max for s in vel)
            return f"La velocidad máxima es de {v} kilómetros por hora."
        if any(s.senal.fin_limitaciones for s in senales):
            return "Ha terminado la limitación anterior: rige la velocidad genérica de la vía."
        return "No veo ninguna señal de límite de velocidad."

    return "No he entendido la pregunta sobre las señales."


# ------------------------------------------------------------------------ #
#  Funcionalidad 2: vehículos
# ------------------------------------------------------------------------ #
def responder_vehiculos(intencion: Intencion, vehiculos, ancho_img: int, cerca_m: float) -> str:
    if not vehiculos:
        return "No veo ningún vehículo."
    vehiculos = sorted(vehiculos, key=lambda v: v.distancia_m if v.distancia_m is not None else 1e9)
    mas_cercano = vehiculos[0]
    acercandose = [v for v in vehiculos if v.se_acerca]

    aviso = ""
    if acercandose:
        v = acercandose[0]
        aviso = f" ¡Atención! {_un(v.nombre).capitalize()} se acerca {v.lado(ancho_img)}, a unos {v.distancia_m:.0f} metros."

    if intencion == Intencion.DISTANCIA:
        delante = [v for v in vehiculos if v.lado(ancho_img) == "delante"]
        ref = delante[0] if delante else mas_cercano
        cerca = [v for v in vehiculos if v.distancia_m is not None and v.distancia_m < cerca_m]
        cercano = "más cercana" if ref.nombre in FEMENINO else "más cercano"
        txt = f"{_el(ref.nombre).capitalize()} {cercano} {ref.lado(ancho_img)} está a unos {ref.distancia_m:.0f} metros."
        if cerca:
            txt += f" Hay {len(cerca)} vehículo{'s' if len(cerca) > 1 else ''} a menos de {cerca_m:.0f} metros."
        return txt + aviso

    # RESALTAR
    conteo: dict[str, int] = {}
    for v in vehiculos:
        conteo[v.nombre] = conteo.get(v.nombre, 0) + 1
    partes = [_un(nombre) if n == 1 else f"{n} {PLURAL.get(nombre, nombre)}"
              for nombre, n in conteo.items()]
    txt = (f"He resaltado {_lista(partes)}. Lo más cercano es {_un(mas_cercano.nombre)} "
           f"{mas_cercano.lado(ancho_img)}, a unos {mas_cercano.distancia_m:.0f} metros.")
    return txt + aviso
