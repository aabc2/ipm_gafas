"""Genera los audios de las preguntas del banco de pruebas con gTTS.

    uv run scripts/generar_audios.py

Crea data/ejemplos/audios/<id>.mp3 para cada fila de data/ejemplos/casos.csv
que aún no tenga audio. Recomendación: grabad también algunos con vuestra
propia voz (y con ruido de coche de fondo) para evaluar Whisper de verdad.
"""
from pathlib import Path

import pandas as pd
from gtts import gTTS

RAIZ = Path(__file__).resolve().parents[1] / "data" / "ejemplos"
casos = pd.read_csv(RAIZ / "casos.csv")
(RAIZ / "audios").mkdir(exist_ok=True)
for _, c in casos.iterrows():
    ruta = RAIZ / "audios" / f"{c['id']}.mp3"
    if any((RAIZ / "audios").glob(f"{c['id']}.*")):
        print(f"{c['id']}: ya existe, lo salto")
        continue
    gTTS(c["pregunta"], lang="es").save(ruta)
    print(f"{c['id']}: {c['pregunta']} -> {ruta.name}")
