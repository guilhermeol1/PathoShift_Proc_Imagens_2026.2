"""Perturbações determinísticas do robustness.csv e geradores aleatórios
(com seed) usados na aumentação de treino e na validação perturbada interna.

Interpretação adotada (o enunciado não fixa as fórmulas), sobre x em [0, 1]:
  brightness_contrast: x' = clip((x - 0.5) * contrast + 0.5 + brightness)
  jpeg:                codificação/decodificação JPEG (OpenCV) com `quality`
  gaussian_blur:       filtro gaussiano isotrópico com desvio `sigma` (pixels)
  gaussian_noise:      x' = clip(x + N(0, stddev)), stddev na escala 0-255,
                       gerado com numpy.random.default_rng(seed)
"""
from __future__ import annotations

import cv2
import numpy as np

FAMILIES = ["brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise"]


def parse_params(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in filter(None, (text or "").split(";")):
        key, value = part.split("=")
        out[key.strip()] = float(value)
    return out


def apply(img: np.ndarray, perturbation: str, params: dict[str, float], seed: int) -> np.ndarray:
    """Aplica uma perturbação a uma imagem RGB uint8."""
    if perturbation in ("none", "", None):
        return img
    if perturbation == "brightness_contrast":
        x = img.astype(np.float32) / 255.0
        x = (x - 0.5) * params["contrast"] + 0.5 + params["brightness"]
        return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    if perturbation == "jpeg":
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(params["quality"])])
        assert ok
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if perturbation == "gaussian_blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=params["sigma"], sigmaY=params["sigma"])
    if perturbation == "gaussian_noise":
        rng = np.random.default_rng(seed)
        x = img.astype(np.float32) + rng.normal(0.0, params["stddev"], img.shape)
        return np.clip(x + 0.5, 0, 255).astype(np.uint8)
    raise ValueError(f"perturbação desconhecida: {perturbation}")


def random_perturbation(rng: np.random.Generator) -> tuple[str, dict[str, float]]:
    """Sorteia família e parâmetros em faixas moderadas, fixadas a priori.

    Usado (com seeds próprias, distintas das do robustness.csv) para:
      - aumentação do treino;
      - a "validação perturbada" interna usada na seleção de configuração.
    """
    family = FAMILIES[rng.integers(len(FAMILIES))]
    if family == "brightness_contrast":
        p = {"brightness": float(rng.uniform(-0.2, 0.2)), "contrast": float(rng.uniform(0.8, 1.3))}
    elif family == "jpeg":
        p = {"quality": float(rng.integers(25, 71))}
    elif family == "gaussian_blur":
        p = {"sigma": float(rng.uniform(0.6, 1.6))}
    else:
        p = {"stddev": float(rng.uniform(6, 16))}
    return family, p
