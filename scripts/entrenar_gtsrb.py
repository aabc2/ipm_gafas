"""Entrena el clasificador de señales en GTSRB (plus de la práctica).

    uv run scripts/entrenar_gtsrb.py                 # 10 épocas por defecto
    uv run scripts/entrenar_gtsrb.py --epocas 15 --tam 64

- Descarga GTSRB con torchvision (~300 MB) en data/gtsrb/.
- Fine-tuning de una ResNet18 preentrenada en ImageNet (transfer learning).
- Validación: 10 % de las *tracks* de cada clase (no de las imágenes, ver
  `separar_por_tracks`). Test: el conjunto oficial de test.
- Guarda: models/gtsrb_resnet18.pt, models/gtsrb_metricas.json,
  models/gtsrb_confusion.png y models/gtsrb_curvas.png (para la memoria).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asistente.config import DIR_DATOS, DIR_MODELOS, dispositivo  # noqa: E402
from asistente.vision import clasificador_gtsrb as cg  # noqa: E402


def separar_por_tracks(muestras: list[tuple[str, int]], frac_val: float = 0.1, semilla: int = 42):
    """Índices de train y val separando por *track*.

    GTSRB guarda ~30 fotos seguidas de la MISMA señal física (una "track",
    archivo `TTTTT_IIIII.ppm`). Si se separa al azar por imagen, val tiene casi
    las mismas fotos que train y sale optimista. Separando tracks enteras, val
    son señales que el modelo nunca ha visto, como en la vida real.
    """
    rng = np.random.default_rng(semilla)
    tracks: dict[tuple[int, str], list[int]] = {}
    for i, (ruta, clase) in enumerate(muestras):
        tracks.setdefault((clase, Path(ruta).name.split("_")[0]), []).append(i)
    train, val = [], []
    for clase in sorted({c for c, _ in tracks}):
        de_clase = sorted(k for k in tracks if k[0] == clase)
        n_val = max(1, round(len(de_clase) * frac_val))
        elegidas = set(map(tuple, rng.permutation(np.array(de_clase, dtype=object))[:n_val]))
        for k in de_clase:
            (val if k in elegidas else train).extend(tracks[k])
    return train, val


def epoca(modelo, loader, device, optim=None, scaler=None, sched=None):
    entrenando = optim is not None
    modelo.train(entrenando)
    perdida_tot, aciertos, total = 0.0, 0, 0
    criterio = nn.CrossEntropyLoss(label_smoothing=0.05 if entrenando else 0.0)
    preds, reales = [], []
    for x, y in tqdm(loader, leave=False, desc="train" if entrenando else "eval"):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(entrenando), torch.autocast(device_type="cuda", enabled=device == "cuda"):
            out = modelo(x)
            perdida = criterio(out, y)
        if entrenando:
            optim.zero_grad(set_to_none=True)
            scaler.scale(perdida).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()  # OneCycle: el learning rate cambia en cada batch
        perdida_tot += perdida.item() * len(y)
        p = out.argmax(1)
        aciertos += (p == y).sum().item()
        total += len(y)
        if not entrenando:
            preds.append(p.cpu())
            reales.append(y.cpu())
    extra = (torch.cat(preds).numpy(), torch.cat(reales).numpy()) if preds else None
    return perdida_tot / total, aciertos / total, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=10)
    ap.add_argument("--tam", type=int, default=64)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = dispositivo()
    print(f"Dispositivo: {device}")
    raiz = DIR_DATOS / "gtsrb"
    DIR_MODELOS.mkdir(exist_ok=True)

    train_aug = datasets.GTSRB(raiz, split="train", transform=cg.transform_train(args.tam), download=True)
    train_eval = datasets.GTSRB(raiz, split="train", transform=cg.transform_eval(args.tam))
    test = datasets.GTSRB(raiz, split="test", transform=cg.transform_eval(args.tam), download=True)

    idx_train, idx_val = separar_por_tracks(train_aug._samples)
    train_ds, val_ds = Subset(train_aug, idx_train), Subset(train_eval, idx_val)

    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device == "cuda")
    dl_train = DataLoader(train_ds, shuffle=True, **kw)
    dl_val = DataLoader(val_ds, **kw)
    dl_test = DataLoader(test, **kw)
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test)}")

    modelo = cg.crear_modelo(preentrenado=True).to(device)
    optim = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=args.lr, epochs=args.epocas,
                                                steps_per_epoch=len(dl_train))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    mejor, ruta = 0.0, DIR_MODELOS / "gtsrb_resnet18.pt"
    t0 = time.time()
    for e in range(1, args.epocas + 1):
        tl, ta, _ = epoca(modelo, dl_train, device, optim, scaler, sched)
        vl, va, _ = epoca(modelo, dl_val, device)
        for k, v in zip(hist, (tl, ta, vl, va)):
            hist[k].append(v)
        print(f"época {e:2d}  train {ta:.3f} (loss {tl:.3f})  val {va:.3f} (loss {vl:.3f})")
        if va > mejor:
            mejor = va
            torch.save({"state_dict": modelo.state_dict(), "img_size": args.tam,
                        "clases": cg.GTSRB_EN}, ruta)

    # ---- Test con el mejor modelo ----
    modelo.load_state_dict(torch.load(ruta, map_location=device, weights_only=True)["state_dict"])
    _, test_acc, (pred, real) = epoca(modelo, dl_test, device)
    print(f"\nACCURACY TEST: {test_acc:.4f}   ({(time.time() - t0) / 60:.1f} min)")

    informe = classification_report(real, pred, target_names=cg.GTSRB_EN, output_dict=True, zero_division=0)
    peores = sorted(((n, d["f1-score"]) for n, d in informe.items() if n in cg.GTSRB_EN), key=lambda x: x[1])[:5]
    metricas = {"test_accuracy": test_acc, "mejor_val_accuracy": mejor, "epocas": args.epocas,
                "tam": args.tam, "historial": hist, "peores_clases_f1": peores}
    (DIR_MODELOS / "gtsrb_metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val"); ax[0].set_title("Pérdida")
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val"); ax[1].set_title("Accuracy")
    for a in ax:
        a.set_xlabel("época"); a.legend()
        a.set_xticks(range(len(hist["train_loss"])), [str(i + 1) for i in range(len(hist["train_loss"]))])
    fig.tight_layout(); fig.savefig(DIR_MODELOS / "gtsrb_curvas.png", dpi=120)

    fig, ax = plt.subplots(figsize=(14, 14))
    ConfusionMatrixDisplay(confusion_matrix(real, pred, normalize="true")).plot(
        ax=ax, include_values=False, cmap="Blues", colorbar=False)
    ax.set_title(f"GTSRB test – accuracy {test_acc:.3f}")
    fig.savefig(DIR_MODELOS / "gtsrb_confusion.png", dpi=110)
    print(f"Guardado en {DIR_MODELOS}")


if __name__ == "__main__":
    main()
