"""Clasificador de señales entrenado por nosotros en GTSRB.

Lo comparten el script de entrenamiento (scripts/entrenar_gtsrb.py) y la
inferencia, para que el preprocesado sea idéntico en los dos.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models, transforms

NUM_CLASES = 43
MEDIA = (0.485, 0.456, 0.406)   # normalización de ImageNet (el backbone viene preentrenado ahí)
STD = (0.229, 0.224, 0.225)

# Nombres en inglés (para CLIP zero-shot y para las gráficas).
GTSRB_EN = [
    "speed limit 20 km/h", "speed limit 30 km/h", "speed limit 50 km/h", "speed limit 60 km/h",
    "speed limit 70 km/h", "speed limit 80 km/h", "end of speed limit 80 km/h", "speed limit 100 km/h",
    "speed limit 120 km/h", "no overtaking", "no overtaking for trucks", "right of way at the next intersection",
    "priority road", "yield", "stop", "no vehicles", "no trucks", "no entry", "general caution",
    "dangerous curve to the left", "dangerous curve to the right", "double curve", "bumpy road",
    "slippery road", "road narrows on the right", "road work", "traffic signals", "pedestrians",
    "children crossing", "bicycles crossing", "beware of ice and snow", "wild animals crossing",
    "end of all speed and passing limits", "turn right ahead", "turn left ahead", "ahead only",
    "go straight or right", "go straight or left", "keep right", "keep left", "roundabout mandatory",
    "end of no overtaking", "end of no overtaking for trucks",
]


def crear_modelo(preentrenado: bool = True) -> nn.Module:
    """ResNet18 preentrenada en ImageNet con la última capa cambiada a 43 clases."""
    pesos = models.ResNet18_Weights.DEFAULT if preentrenado else None
    modelo = models.resnet18(weights=pesos)
    modelo.fc = nn.Linear(modelo.fc.in_features, NUM_CLASES)
    return modelo


def transform_eval(tam: int = 64):
    return transforms.Compose([
        transforms.Resize((tam, tam)),
        transforms.ToTensor(),
        transforms.Normalize(MEDIA, STD),
    ])


def transform_train(tam: int = 64):
    # OJO: sin volteo horizontal. Voltear una señal cambia su significado
    # (curva a la izquierda <-> curva a la derecha, girar izq. <-> der.).
    return transforms.Compose([
        transforms.Resize((tam, tam)),
        transforms.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEDIA, STD),
    ])


def cargar(ruta, device: str) -> tuple[nn.Module, int] | None:
    """Carga los pesos entrenados. Devuelve None si aún no se ha entrenado."""
    try:
        ckpt = torch.load(ruta, map_location=device, weights_only=True)
    except FileNotFoundError:
        return None
    modelo = crear_modelo(preentrenado=False)
    modelo.load_state_dict(ckpt["state_dict"])
    modelo.to(device).eval()
    return modelo, int(ckpt.get("img_size", 64))
