"""Ejecuta el banco de pruebas y calcula métricas para la memoria.

    uv run scripts/evaluar.py              # usa los audios (Whisper incluido)
    uv run scripts/evaluar.py --texto      # salta Whisper y usa la pregunta escrita

Resultado: outputs/evaluacion.csv + resumen por pantalla
(acierto de intención, acierto de respuesta, WER de Whisper, tiempos).

Una respuesta es correcta si contiene las palabras de `respuesta_contiene` y, si el caso
tiene `valor_referencia` (recuentos, distancias), si el primer número que dice cae en ese rango.
"""
from __future__ import annotations

import argparse
import re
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


_NUMEROS = {"un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
            "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10}


def numero_respuesta(texto: str) -> float | None:
    """Primer número de la respuesta, en cifras o en palabras («Cuento 48», «Cuento una: ...»)."""
    for palabra in normalizar(texto).split():
        if re.fullmatch(r"\d+(\.\d+)?", palabra):
            return float(palabra)
        if palabra in _NUMEROS:
            return float(_NUMEROS[palabra])
    return None


def en_rango(valor: float | None, referencia: str) -> bool:
    """`referencia` = "5" (exacto), "4-6" (rango) o "20±4" (tolerancia)."""
    if valor is None:
        return False
    ref = referencia.replace(" ", "").replace(",", ".")
    if "±" in ref:
        centro, tol = map(float, ref.split("±"))
        return centro - tol <= valor <= centro + tol
    if "-" in ref:
        lo, hi = map(float, ref.split("-"))
        return lo <= valor <= hi
    return valor == float(ref)


def respuesta_correcta(respuesta: str, contiene: str, referencia: str) -> bool | None:
    """Correcta si contiene las palabras esperadas Y, si hay valor de referencia, el número cuadra."""
    if not contiene and not referencia:
        return None
    ok = all(normalizar(k) in normalizar(respuesta) for k in contiene.split("|") if k)
    if referencia:
        ok = ok and en_rango(numero_respuesta(respuesta), referencia)
    return ok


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
        referencia = str(c.get("valor_referencia", "")) if pd.notna(c.get("valor_referencia")) else ""
        fila = {
            "id": c["id"], "tipo": c["tipo"], "pregunta": c["pregunta"], "transcripcion": r.transcripcion,
            "wer": wer(c["pregunta"], r.transcripcion) if audio else None,
            "intencion": r.intencion.intencion.value, "intencion_ok": r.intencion.intencion.value == c["intencion_esperada"],
            "respuesta": r.respuesta,
            "valor": numero_respuesta(r.respuesta) if referencia else None,
            "valor_referencia": referencia or None,
            "respuesta_ok": respuesta_correcta(r.respuesta, esperado, referencia),
            **{f"t_{k}": round(v, 3) for k, v in tiempos.items()},
        }
        filas.append(fila)
        marca = {True: "✓", False: "✗", None: "·"}[fila["respuesta_ok"]]
        print(f"[{c['id']}] {fila['intencion_ok'] and '✓' or '✗'} intención | {marca} respuesta | {r.respuesta}")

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
        ok = df["respuesta_ok"].dropna().astype(bool)
        print(f"Acierto de respuesta: {ok.mean():.0%} ({ok.sum()} de {len(ok)} casos puntuables)")
    if df["wer"].notna().any():
        print(f"WER medio de Whisper: {df['wer'].dropna().mean():.2%}")
    print(df.filter(like="t_").mean().round(2).to_string())


if __name__ == "__main__":
    main()
