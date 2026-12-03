"""Ejecuta el banco de pruebas y calcula métricas para la memoria.

    uv run scripts/evaluar.py              # usa los audios (Whisper incluido)
    uv run scripts/evaluar.py --texto      # salta Whisper y usa la pregunta escrita

Resultado: outputs/evaluacion.csv + resumen por pantalla
(acierto de intención, acierto de respuesta, WER de Whisper, tiempos).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from asistente.intencion import normalizar  # noqa: E402
from asistente.pipeline import Asistente  # noqa: E402

EJ = RAIZ / "data" / "ejemplos"


def wer(ref: str, hip: str) -> float:
    """Word Error Rate = (sustituciones + borrados + inserciones) / palabras de referencia."""
    r, h = normalizar(ref).split(), normalizar(hip).split()
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1][-1] / max(1, len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texto", action="store_true", help="no usar audio (saltar Whisper)")
    args = ap.parse_args()

    asistente = Asistente()
    filas = []
    for _, c in pd.read_csv(EJ / "casos.csv").iterrows():
        archivo = EJ / c["archivo"]
        if not archivo.exists():
            print(f"[{c['id']}] falta {archivo}, lo salto")
            continue
        audios = list((EJ / "audios").glob(f"{c['id']}.*"))
        audio = None if args.texto or not audios else audios[0]
        texto = c["pregunta"] if audio is None else None
        try:
            if c["tipo"] == "video":
                r = asistente.procesar_video(archivo, audio=audio, texto=texto, nombre_salida=f"eval_{c['id']}")
                tiempos = {"total": r.segundos_proceso}
            else:
                r = asistente.procesar(archivo, audio=audio, texto=texto, nombre_salida=f"eval_{c['id']}")
                tiempos = r.tiempos
        except Exception as e:  # que un caso roto no pare la evaluación
            print(f"[{c['id']}] ERROR: {e}")
            continue
        esperado = str(c["respuesta_contiene"]) if pd.notna(c["respuesta_contiene"]) else ""
        fila = {
            "id": c["id"], "tipo": c["tipo"], "pregunta": c["pregunta"], "transcripcion": r.transcripcion,
            "wer": wer(c["pregunta"], r.transcripcion) if audio else None,
            "intencion": r.intencion.intencion.value, "intencion_ok": r.intencion.intencion.value == c["intencion_esperada"],
            "respuesta": r.respuesta,
            "respuesta_ok": all(normalizar(k) in normalizar(r.respuesta) for k in esperado.split("|") if k) if esperado else None,
            **{f"t_{k}": round(v, 3) for k, v in tiempos.items()},
        }
        filas.append(fila)
        print(f"[{c['id']}] {fila['intencion_ok'] and '✓' or '✗'} intención | {r.respuesta}")

    if not filas:
        print("No se ha evaluado ningún caso: añade imágenes/vídeos en data/ejemplos/.")
        return
    df = pd.DataFrame(filas)
    (RAIZ / "outputs").mkdir(exist_ok=True)
    df.to_csv(RAIZ / "outputs" / "evaluacion.csv", index=False)
    print("\n===== RESUMEN =====")
    print(f"Casos: {len(df)}")
    print(f"Acierto de intención: {df['intencion_ok'].mean():.0%}")
    if df["respuesta_ok"].notna().any():
        print(f"Acierto de respuesta: {df['respuesta_ok'].dropna().astype(bool).mean():.0%}")
    if df["wer"].notna().any():
        print(f"WER medio de Whisper: {df['wer'].dropna().mean():.2%}")
    print(df.filter(like="t_").mean().round(2).to_string())


if __name__ == "__main__":
    main()
