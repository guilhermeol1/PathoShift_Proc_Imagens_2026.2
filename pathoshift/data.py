"""Leitura dos manifestos oficiais e das imagens TIFF."""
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
    """Raiz do pacote de imagens (a pasta que contém NCT-CRC-HE-100K-NONORM/).

    Definida pela variável de ambiente PATHOSHIFT_DATA; padrão: ./data
    """
    return Path(os.environ.get("PATHOSHIFT_DATA", PROJECT_ROOT / "data"))


def load_manifest(name: str) -> pd.DataFrame:
    """Carrega train, validation ou robustness com uma coluna `path` uniforme."""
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
    """Lê um tile TIFF como RGB uint8 (224x224x3)."""
    full = data_root() / rel_path
    # np.fromfile + imdecode em vez de cv2.imread: no Windows, cv2.imread
    # não abre caminhos com acentos ou outros caracteres fora do ASCII.
    try:
        buf = np.fromfile(full, dtype=np.uint8)
    except OSError as exc:
        raise FileNotFoundError(full) from exc
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"não foi possível decodificar a imagem: {full}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
