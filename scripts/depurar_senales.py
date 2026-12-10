"""Explica, caja por caja, qué ha hecho el detector de señales con una imagen.

    uv run scripts/depurar_senales.py data/ejemplos/imagenes/stop.jpg

Para cada caja que encuentra YOLO-World muestra el prompt y la confianza del
detector, lo que ve CLIP (familia o rechazo), lo que dice la ResNet, la
validación cruzada, el OCR y la decisión final con su motivo. También muestra
las líneas y guarda outputs/depuracion_<foto>.jpg con TODAS las cajas
(verde = aceptada, rojo = descartada).
"""
import sys
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from asistente.config import CONFIG  # noqa: E402
from asistente.vision import dibujo  # noqa: E402
from asistente.vision.lineas import detectar_lineas  # noqa: E402
from asistente.vision.senales import DetectorSenales  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    ruta = Path(sys.argv[1])
    img = cv2.imread(str(ruta))
    if img is None:
        raise SystemExit(f"No puedo abrir {ruta}")
    det = DetectorSenales(CONFIG)

    senales = det.detectar(img)
    print(f"\n=== SEÑALES ({len(det.traza)} cajas de YOLO-World) ===")
    salida = img.copy()
    for n, t in enumerate(det.traza, 1):
        print(f"\n[{n}] caja={t['caja']}  prompt='{t['prompt']}'  conf_det={t['conf_det']}")
        for k in ("clip_tipo", "resnet", "clip43", "validacion", "ocr"):
            if k in t:
                print(f"    {k:11s}: {t[k]}")
        decision = t.get("decision", "?")
        print(f"    -> {decision}")
        aceptada = decision.startswith("ACEPTADA") or (decision.startswith("semáforo") and "apagado" not in decision)
        color = dibujo.VERDE if aceptada else dibujo.ROJO
        dibujo.caja(salida, t["caja"], color)
        salida = dibujo.texto(salida, str(n), (t["caja"][0], t["caja"][1] - 30), fondo=color)
    if not det.traza:
        print(f"YOLO-World no ha encontrado nada. Prueba a bajar CONFIG.conf_senales (ahora {CONFIG.conf_senales}).")
    print(f"\nAceptadas: {[s.senal.nombre for s in senales]}")
    print(f"Vistas pero no interpretables: {det.rechazados}")

    print(f"\n=== LÍNEAS (P(carretera) según CLIP = {det.prob_calzada(img):.2f}) ===")
    if det.es_calzada(img):
        for l in detectar_lineas(img):
            print(f"  {l.lado:9s} {l.tipo:12s} color={l.color:8s} relleno={l.relleno:.2f} trozos={l.n_segmentos}")
    else:
        print("  No parece una carretera vista desde el coche: no se buscan líneas.")

    destino = RAIZ / "outputs" / f"depuracion_{ruta.stem}.jpg"
    destino.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(destino), salida)
    print(f"\nImagen con todas las cajas: {destino}")


if __name__ == "__main__":
    main()
