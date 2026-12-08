"""Extração de features de cor e textura (76 dimensões)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def color_features(img: np.ndarray) -> np.ndarray:
    """Histogramas HSV e estatísticas LAB."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    n = img.shape[0] * img.shape[1]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32) / 255.0
    return np.concatenate([h / n, s / n, v / n, lab.mean(0), lab.std(0)])


def lbp_features(gray: np.ndarray) -> np.ndarray:
    """Histogramas LBP uniformes."""
    out = []
    for p, r in ((8, 1), (16, 2)):
        codes = local_binary_pattern(gray, p, r, method="uniform")
        hist, _ = np.histogram(codes, bins=p + 2, range=(0, p + 2))
        out.append(hist / codes.size)
    return np.concatenate(out)


def glcm_features(gray: np.ndarray) -> np.ndarray:
    """Propriedades da matriz de coocorrência (GLCM)."""
    q = (gray // 8).astype(np.uint8)  # 32 níveis
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    props = [graycoprops(glcm, p).mean(axis=1) for p in ("contrast", "homogeneity", "energy", "correlation")]
    return np.concatenate(props)


def focus_features(gray: np.ndarray) -> np.ndarray:
    """Medidas de nitidez (Laplaciano e Sobel)."""
    g = gray.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F).var()
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.array([np.log1p(lap), np.sqrt(gx ** 2 + gy ** 2).mean() / 255.0])


def extract(img: np.ndarray) -> np.ndarray:
    """Vetor completo de features da imagem."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.concatenate([color_features(img), lbp_features(gray), glcm_features(gray),
                           focus_features(gray)]).astype(np.float32)


FEATURE_GROUPS = {"color": slice(0, 38), "lbp": slice(38, 66), "glcm": slice(66, 74), "focus": slice(74, 76)}
