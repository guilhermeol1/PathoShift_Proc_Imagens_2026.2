"""Leitura dos manifestos e das imagens."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = PROJECT_ROOT / "manifests"
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def data_root() -> Path:
    """Pasta raiz das imagens (variável PATHOSHIFT_DATA, padrão ./data)."""
    return Path(os.environ.get("PATHOSHIFT_DATA", PROJECT_ROOT / "data"))


def load_manifest(name: str) -> pd.DataFrame:
    """Carrega um manifesto (train, validation ou robustness)."""
    df = pd.read_csv(MANIFEST_DIR / f"{name}.csv", dtype=str)
    if name == "robustness":
        df["path"] = df["source_image_path"]
    else:
        df["path"] = df["image_path"]
        df["perturbation"] = "none"
        df["parameters"] = ""
        df["seed"] = "0"
    return df.reset_index(drop=True)


def read_rgb(rel_path: str) -> np.ndarray:
    """Lê uma imagem como RGB."""
    full = data_root() / rel_path
    # imdecode em vez de imread: suporta caminhos com acentos no Windows
    try:
        buf = np.fromfile(full, dtype=np.uint8)
    except OSError as exc:
        raise FileNotFoundError(full) from exc
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"não foi possível decodificar a imagem: {full}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
