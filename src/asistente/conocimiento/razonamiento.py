"""Razonamiento: combina lo que se ha visto (señales, líneas, vehículos) con la
intención del usuario para generar la respuesta hablada.

Son reglas explícitas a propósito: así cada respuesta se puede justificar
("no puedes adelantar porque la línea izquierda es continua"). Principio de
diseño: el asistente INFORMA y AYUDA, la decisión final es del conductor.
"""
from __future__ import annotations

from ..intencion import Intencion


def decimal(x: float) -> str:
    """Un decimal con coma, como se lee en español («1,5 segundos», no «uno punto cinco»)."""
    return f"{x:.1f}".replace(".", ",")


PLURAL = {"coche": "coches", "camión": "camiones", "autobús": "autobuses",
          "moto": "motos", "bicicleta": "bicicletas", "peatón": "peatones"}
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


def _conteo(vehiculos) -> str:
    """'un coche, 2 motos y un peatón'."""
    conteo: dict[str, int] = {}
    for v in vehiculos:
        conteo[v.nombre] = conteo.get(v.nombre, 0) + 1
    return _lista([_un(nombre) if n == 1 else f"{n} {PLURAL.get(nombre, nombre)}"
                   for nombre, n in conteo.items()])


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
def responder_senales(intencion: Intencion, senales, lineas, otros: list[str] | None = None) -> str:
    """otros: cosas vistas que no son señales que sepamos leer (p. ej. "un panel luminoso de información")."""
    senales = _unicas(senales)
    linea_izq = next((l for l in lineas if l.lado == "izquierda"), None)

    if intencion == Intencion.SIGNIFICADO:
        if not senales:
            otros_unicos = [o for o in dict.fromkeys(otros or []) if o != "un panel"] or list(dict.fromkeys(otros or []))
            if otros_unicos:
                return (f"No veo ninguna señal de tráfico que conozca. Veo {otros_unicos[0]}, "
                        "pero todavía no sé leer su contenido.")
            return "No veo ninguna señal de tráfico."
        partes = [f"{_nombre(s).capitalize()}: {s.senal.explicacion}" for s in senales[:3]]
        return " ".join(partes)

    if intencion == Intencion.ADELANTAR:
        prohibe = [s for s in senales if s.senal.adelantar is False]
        if prohibe:
            return f"No puedes adelantar: hay una señal de {_nombre(prohibe[0])}."
        if linea_izq and linea_izq.tipo == "continua":
            return "No puedes adelantar ni cambiar de carril: la línea de la izquierda es continua."
        if linea_izq and linea_izq.tipo == "discontinua":
            fin = " Además, ha terminado la prohibición de adelantar." if any(s.senal.adelantar for s in senales) else ""
            return ("La línea de la izquierda es discontinua, así que está permitido adelantar." + fin +
                    " Comprueba antes que no viene nadie y que tienes visibilidad.")
        return ("No distingo la línea de la izquierda con suficiente fiabilidad para valorar si puedes "
                "adelantar, y no veo señales que lo prohíban. Compruébalo tú antes de hacerlo.")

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
        if no:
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
#  Funcionalidad 2: riesgo de colisión
# ------------------------------------------------------------------------ #
def responder_riesgo(obstaculos, ttc_s: float | None, cfg, video: bool = False) -> str:
    """obstaculos: los del pasillo, del más cercano al más lejano (vision/riesgo.py).
    ttc_s: tiempo hasta el choque (solo en vídeo; en el vídeo, el peor momento)."""
    if video and ttc_s is not None and ttc_s < cfg.ttc_aviso_s:
        r = f"Sí, hay riesgo: en el peor momento el choque habría sido en {decimal(ttc_s)} segundos."
        if obstaculos:
            r += f" Ahora tienes {obstaculos[0].nombre} delante, a unos {obstaculos[0].distancia_m:.0f} metros."
        return r
    if not obstaculos:
        return (f"El camino parece despejado: no veo obstáculos en tu carril en los próximos "
                f"{cfg.distancia_media_m:.0f} metros.")
    o = obstaculos[0]
    if o.distancia_m < cfg.distancia_cerca_m:
        r = f"Cuidado: tienes {o.nombre} delante, a unos {o.distancia_m:.0f} metros. Mantén la distancia y prepárate para frenar."
    else:
        r = f"Tienes {o.nombre} delante, a unos {o.distancia_m:.0f} metros. Por ahora no hay riesgo inmediato."
    if ttc_s is not None:
        r += f" Al ritmo actual llegarías en {decimal(ttc_s)} segundos."
    return r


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
            txt += f" A menos de {cerca_m:.0f} metros hay {_conteo(cerca)}."
        return txt + aviso

    # RESALTAR
    txt = (f"He resaltado {_conteo(vehiculos)}. Lo más cercano es {_un(mas_cercano.nombre)} "
           f"{mas_cercano.lado(ancho_img)}, a unos {mas_cercano.distancia_m:.0f} metros.")
    return txt + aviso


# ------------------------------------------------------------------------ #
#  Funcionalidad 3: cualquier objeto y escena
# ------------------------------------------------------------------------ #
def _es_femenino(objeto: str) -> bool:
    """Aproximación por la terminación de la primera palabra ('persona', 'papelera', 'señal')."""
    p = objeto.split()[0].lower() if objeto else ""
    if p in {"señal", "señales", "mano", "manos", "moto", "motos", "foto", "fotos"}:
        return True
    return p.endswith(("a", "as", "ión", "iones", "dad", "dades")) and p not in {"día", "días", "mapa", "mapas"}


def responder_general(intencion: Intencion, objeto: str, dets, ancho_img: int) -> str:
    fem = _es_femenino(objeto)
    if intencion == Intencion.CONTAR:
        if not dets:
            return f"No veo {'ninguna' if fem else 'ninguno'}."
        if len(dets) == 1:
            return f"Cuento {'una' if fem else 'uno'}: {dets[0].lado(ancho_img)}. {'La' if fem else 'Lo'} he marcado."
        return f"Cuento {len(dets)}. {'Las' if fem else 'Los'} he marcado en la imagen."

    # BUSCAR: "Márcame la papelera", "¿Hay algún peatón?", "¿Dónde está la bici?"
    if not dets:
        return f"No encuentro «{objeto}» en la imagen."
    mejor = dets[0]
    duda = " Aunque no estoy del todo seguro." if mejor.confianza < 0.3 else ""
    if len(dets) == 1:
        return f"Sí, {'la' if fem else 'lo'} he marcado: está {mejor.lado(ancho_img)}.{duda}"
    return (f"Sí, he marcado {len(dets)}. {'La' if fem else 'El'} más {'clara' if fem else 'claro'} está "
            f"{mejor.lado(ancho_img)}.{duda}")


def responder_descripcion(descripcion_es: str) -> str:
    d = descripcion_es.strip().rstrip(".")
    if not d:
        return "No sé describir bien esta imagen."
    return f"Veo {d[0].lower() + d[1:]}."


# ------------------------------------------------------------------------ #
#  Funcionalidad 4: somnolencia
# ------------------------------------------------------------------------ #
def responder_somnolencia(cabezadas: list[float]) -> str:
    """`cabezadas`: segundos del vídeo en los que se detectó una cabezada."""
    if not cabezadas:
        return "No he detectado cabezadas: has mantenido la mirada a la altura de la carretera."
    if len(cabezadas) == 1:
        return (f"He detectado una cabezada en el segundo {cabezadas[0]:.0f}. "
                "Si tienes sueño, para a descansar en cuanto puedas.")
    seg = _lista([f"{t:.0f}" for t in cabezadas])
    return (f"He detectado {len(cabezadas)} cabezadas, en los segundos {seg}. "
            "Es señal de somnolencia: para a descansar en cuanto puedas.")


def responder_pregunta(respuesta_en: str, respuesta_es: str) -> str:
    """Respuesta de BLIP-VQA (en inglés y ya traducida) convertida en una frase."""
    r = respuesta_en.strip().lower()
    if r in {"yes", "yeah"}:
        return "Sí."
    if r == "no":
        return "No."
    if not r:
        return "No sé responder a eso con esta imagen."
    return f"Por lo que veo: {respuesta_es.strip().rstrip('.')}."
