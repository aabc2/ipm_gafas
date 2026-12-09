"""Compara, sobre el test oficial de GTSRB, CLIP zero-shot (sin entrenar) con
nuestra ResNet18 entrenada (scripts/entrenar_gtsrb.py).

    python scripts/comparar_clip_gtsrb.py

Usa exactamente los mismos prompts y el mismo modelo que el asistente cuando
aún no hay ResNet (plan B de vision/senales.py). Guarda la comparación en
models/gtsrb_comparacion.json y models/gtsrb_comparacion.png (para la memoria).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asistente.config import CONFIG, DIR_DATOS, DIR_MODELOS  # noqa: E402
from asistente.vision import clasificador_gtsrb as cg  # noqa: E402


def _pil(lote):
    return [x for x, _ in lote], torch.tensor([y for _, y in lote])


def evaluar_clip(test, device) -> tuple[np.ndarray, float]:
    from asistente.herramientas import preparar_transformers
    preparar_transformers()
    from transformers import CLIPModel, CLIPProcessor

    modelo = CLIPModel.from_pretrained(CONFIG.clip_modelo).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CONFIG.clip_modelo)
    with torch.no_grad():
        t = proc(text=[f"a traffic sign: {n}" for n in cg.GTSRB_EN], return_tensors="pt", padding=True).to(device)
        txt = modelo.get_text_features(**t)
        txt = getattr(txt, "pooler_output", txt)
        txt = txt / txt.norm(dim=-1, keepdim=True)
    preds = []
    t0 = time.time()
    for imgs, _ in tqdm(DataLoader(test, batch_size=256, collate_fn=_pil), desc="CLIP"):
        with torch.no_grad():
            px = proc(images=imgs, return_tensors="pt").to(device)
            e = modelo.get_image_features(**px)
            e = getattr(e, "pooler_output", e)
            e = e / e.norm(dim=-1, keepdim=True)
            preds.append((e @ txt.T).argmax(-1).cpu())
    return torch.cat(preds).numpy(), (time.time() - t0) / len(test) * 1000


def evaluar_resnet(test, device) -> tuple[np.ndarray, float]:
    r = cg.cargar(CONFIG.gtsrb_pesos, device)
    if r is None:
        raise SystemExit("Primero entrena la ResNet: python scripts/entrenar_gtsrb.py")
    modelo, tam = r
    tf = cg.transform_eval(tam)
    preds = []
    t0 = time.time()
    for imgs, _ in tqdm(DataLoader(test, batch_size=256, collate_fn=_pil), desc="ResNet"):
        x = torch.stack([tf(i) for i in imgs]).to(device)
        with torch.no_grad():
            preds.append(modelo(x).argmax(-1).cpu())
    return torch.cat(preds).numpy(), (time.time() - t0) / len(test) * 1000


def main():
    device = CONFIG.device
    test = datasets.GTSRB(DIR_DATOS / "gtsrb", split="test", download=True)
    reales = np.array([y for _, y in test._samples])

    resultados = {}
    for nombre, f in (("CLIP zero-shot", evaluar_clip), ("ResNet18 (nuestra)", evaluar_resnet)):
        pred, ms = f(test, device)
        por_clase = [float((pred[reales == c] == c).mean()) for c in range(cg.NUM_CLASES)]
        resultados[nombre] = {"accuracy": float((pred == reales).mean()), "ms_por_imagen": ms,
                              "accuracy_por_clase": por_clase}
        print(f"{nombre:20s} accuracy {resultados[nombre]['accuracy']:.4f}   {ms:.2f} ms/imagen")

    (DIR_MODELOS / "gtsrb_comparacion.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False))

    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(cg.NUM_CLASES)
    for k, (nombre, r) in enumerate(resultados.items()):
        ax.bar(x + (k - 0.5) * 0.4, r["accuracy_por_clase"], 0.4, label=f"{nombre} ({r['accuracy']:.1%})")
    ax.set_xticks(x, cg.GTSRB_EN, rotation=90, fontsize=7)
    ax.set_ylabel("accuracy en test")
    ax.set_title("GTSRB test oficial: CLIP zero-shot frente a la ResNet18 entrenada", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(DIR_MODELOS / "gtsrb_comparacion.png", dpi=120)
    print(f"Guardado en {DIR_MODELOS}")


if __name__ == "__main__":
    main()
