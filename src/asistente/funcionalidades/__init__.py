"""Registro de funcionalidades y monitores.

Las clases se cargan por nombre y solo cuando hacen falta: así, preguntar por
las cabezadas no importa PyTorch ni carga ningún modelo de visión.

Para añadir una funcionalidad nueva:
  1. Nueva intención y su regla en intencion.py, con su clave en FUNCIONALIDAD.
  2. Una clase que herede de base.Funcionalidad en este paquete.
  3. Una línea en FUNCIONALIDADES (y en MONITORES si debe estar siempre activa en vídeo).
"""
from __future__ import annotations

import importlib

from ..config import Config
from ..intencion import ResultadoIntencion
from .base import Aviso, Funcionalidad, ProcesadorVideo, Salida

# clave -> "módulo:Clase" (relativo a este paquete)
FUNCIONALIDADES: dict[str, str] = {
    "senales": "senales:FuncionalidadSenales",
    "vehiculos": "vehiculos:FuncionalidadVehiculos",
    "general": "general:FuncionalidadGeneral",
    "somnolencia": "somnolencia:FuncionalidadSomnolencia",
}

# Monitores siempre activos en vídeo: clave -> "módulo:Clase"
MONITORES: dict[str, str] = {
    "somnolencia": "somnolencia:VigilanciaSueno",
}

__all__ = ["Aviso", "Funcionalidad", "ProcesadorVideo", "Salida", "Registro",
           "FUNCIONALIDADES", "MONITORES"]


def _cargar(ruta: str):
    modulo, clase = ruta.split(":")
    return getattr(importlib.import_module(f".{modulo}", __package__), clase)


class Registro:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._instancias: dict[str, Funcionalidad] = {}

    def funcionalidad(self, clave: str | None) -> Funcionalidad | None:
        """Instancia (una sola vez) la funcionalidad. Sus modelos se cargan al usarlos."""
        if clave is None or clave not in FUNCIONALIDADES:
            return None
        if clave not in self._instancias:
            self._instancias[clave] = _cargar(FUNCIONALIDADES[clave])(self.cfg)
        return self._instancias[clave]

    def para(self, ri: ResultadoIntencion) -> Funcionalidad | None:
        return self.funcionalidad(ri.funcionalidad)

    def monitores(self, excluir: str | None = None) -> list[ProcesadorVideo]:
        """Monitores NUEVOS para un vídeo (cada vídeo empieza con su estado limpio)."""
        return [_cargar(ruta)(self.cfg) for clave, ruta in MONITORES.items() if clave != excluir]
