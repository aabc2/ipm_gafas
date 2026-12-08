"""Monta el zip de la entrega: notebook ejecutado, código, ejemplos de entrada y
salida, modelo entrenado con sus métricas y el documento de seguimiento.

    python scripts/empaquetar_entrega.py --seguimiento ruta/Seguimiento_Sesion3.docx --salida ../Entrega

Antes: ejecutar el notebook entero (para que lleve las salidas) y scripts/evaluar.py
(para que outputs/ tenga las imágenes y vídeos anotados de cada caso).
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

# (origen relativo a la raíz, patrón) -> se guarda con la misma ruta dentro del zip
INCLUIR = [
    ("notebooks", "practica.ipynb"),
    (".", "README.md"), (".", "pyproject.toml"), (".", "app.py"),
    ("src", "**/*.py"),
    ("scripts", "*.py"),
    ("tests", "*.py"),
    ("data/ejemplos", "casos.csv"), ("data/ejemplos", "CREDITOS.md"),
    ("data/ejemplos/imagenes", "*.jpg"), ("data/ejemplos/videos", "*.mp4"), ("data/ejemplos/audios", "*.mp3"),
    ("models", "gtsrb_resnet18.pt"), ("models", "gtsrb_*.json"), ("models", "gtsrb_*.png"),
    ("outputs", "evaluacion.csv"), ("outputs", "eval_*.jpg"), ("outputs", "eval_*.mp4"), ("outputs", "eval_*.mp3"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seguimiento", required=True, help="documento de seguimiento final (.docx)")
    ap.add_argument("--salida", default=str(RAIZ.parent / "Entrega"), help="carpeta donde dejar el zip")
    ap.add_argument("--nombre", default="IPM_Asistente_AR_conduccion.zip")
    args = ap.parse_args()

    destino = Path(args.salida)
    destino.mkdir(parents=True, exist_ok=True)
    ruta_zip = destino / args.nombre
    archivos = []
    for carpeta, patron in INCLUIR:
        archivos += [p for p in sorted((RAIZ / carpeta).glob(patron)) if p.is_file() and "__pycache__" not in p.parts]
    faltan = [f"{c}/{p}" for c, p in INCLUIR if not list((RAIZ / c).glob(p))]
    if faltan:
        print("Aviso, no hay nada en:", ", ".join(faltan))

    with zipfile.ZipFile(ruta_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in archivos:
            z.write(f, Path("ipm_gafas") / f.relative_to(RAIZ))
        seg = Path(args.seguimiento)
        z.write(seg, Path("seguimiento") / seg.name)
    print(f"{ruta_zip}  ({len(archivos) + 1} archivos, {ruta_zip.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
