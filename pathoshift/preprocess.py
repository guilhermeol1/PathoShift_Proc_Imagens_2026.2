"""Pré-processamentos: padronização de cor LAB e filtro de mediana."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

PREPROCESSINGS = ["none", "lab_norm", "denoise", "lab_norm+denoise"]

# Referência LAB calculada no treino (scripts/compute_reference.py)
_REF_FILE = Path(__file__).resolve().parent.parent / "results" / "lab_reference.json"
_REF: dict | None = None


def lab_reference() -> dict:
    """Carrega a referência LAB."""
    global _REF
    if _REF is None:
        _REF = json.loads(_REF_FILE.read_text())
    return _REF


def lab_norm(img: np.ndarray, ref: dict | None = None) -> np.ndarray:
    """Padroniza a cor no espaço LAB (Reinhard)."""
    ref = ref or lab_reference()
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    mean = lab.reshape(-1, 3).mean(0)
    std = lab.reshape(-1, 3).std(0) + 1e-6
    lab = (lab - mean) / std * np.array(ref["std"], np.float32) + np.array(ref["mean"], np.float32)
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def denoise(img: np.ndarray) -> np.ndarray:
    """Filtro de mediana 3x3."""
    return cv2.medianBlur(img, 3)


def apply(img: np.ndarray, name: str) -> np.ndarray:
    """Aplica o pré-processamento pelo nome."""
    if name == "none":
        return img
    for step in name.split("+"):
        img = lab_norm(img) if step == "lab_norm" else denoise(img) if step == "denoise" else None
        if img is None:
            raise ValueError(f"pré-processamento desconhecido: {name}")
    return img
