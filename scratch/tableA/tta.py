"""Test-time augmentation para segmentación 2D."""

import numpy as np
import torch


DEFAULT_VARIANTS = ("identity", "hflip", "vflip", "hv", "rot90", "rot270")


def _apply(x, variant):
    if variant == "identity":
        return x
    if variant == "hflip":
        return torch.flip(x, dims=[3])
    if variant == "vflip":
        return torch.flip(x, dims=[2])
    if variant == "hv":
        return torch.flip(x, dims=[2, 3])
    if variant == "rot90":
        return torch.rot90(x, 1, dims=[2, 3])
    if variant == "rot270":
        return torch.rot90(x, 3, dims=[2, 3])
    raise ValueError(f"Variante TTA desconocida: {variant}")


def _invert(x, variant):
    if variant == "identity":
        return x
    if variant == "hflip":
        return torch.flip(x, dims=[3])
    if variant == "vflip":
        return torch.flip(x, dims=[2])
    if variant == "hv":
        return torch.flip(x, dims=[2, 3])
    if variant == "rot90":
        return torch.rot90(x, 3, dims=[2, 3])
    if variant == "rot270":
        return torch.rot90(x, 1, dims=[2, 3])
    raise ValueError(f"Variante TTA desconocida: {variant}")


@torch.no_grad()
def predict_slice_tta(model, x, device, variants=DEFAULT_VARIANTS):
    """Devuelve mask, mapa de confianza y disagreement entre variantes.

    x: tensor [1,1,H,W] ya preprocesado.
    """
    model.eval()
    probs_sum = None
    preds = []

    for variant in variants:
        xv = _apply(x, variant).to(device)
        logits = model(xv)
        probs = torch.softmax(logits, dim=1)
        probs = _invert(probs, variant).cpu()

        probs_sum = probs if probs_sum is None else probs_sum + probs
        preds.append(probs.argmax(1))

    probs_mean = probs_sum / len(variants)
    final = probs_mean.argmax(1)[0].numpy().astype(np.uint8)
    confidence = probs_mean.max(1)[0][0].numpy().astype(np.float32)

    final_t = torch.from_numpy(final)
    disagreement = float(
        np.mean([(p[0] != final_t).float().mean().item() for p in preds])
    )

    return final, confidence, disagreement
