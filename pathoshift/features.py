"""Descritores clássicos de cor e textura (vetor de 76 dimensões).

Cor  (38): histogramas HSV (H 16, S 8, V 8 bins) + média/desvio LAB (6)
LBP  (28): padrões binários locais uniformes, (P=8,R=1) e (P=16,R=2)
GLCM (8):  contraste, homogeneidade, energia e correlação, d=1 e d=3,
           média sobre 4 ângulos, cinza quantizado em 32 níveis
Foco (2):  variância do Laplaciano e magnitude média do gradiente (Sobel)
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def color_features(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    n = img.shape[0] * img.shape[1]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32) / 255.0
    return np.concatenate([h / n, s / n, v / n, lab.mean(0), lab.std(0)])


def lbp_features(gray: np.ndarray) -> np.ndarray:
    out = []
    for p, r in ((8, 1), (16, 2)):
        codes = local_binary_pattern(gray, p, r, method="uniform")
        hist, _ = np.histogram(codes, bins=p + 2, range=(0, p + 2))
        out.append(hist / codes.size)
    return np.concatenate(out)


def glcm_features(gray: np.ndarray) -> np.ndarray:
    q = (gray // 8).astype(np.uint8)  # 32 níveis
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    props = [graycoprops(glcm, p).mean(axis=1) for p in ("contrast", "homogeneity", "energy", "correlation")]
    return np.concatenate(props)


def focus_features(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F).var()
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.array([np.log1p(lap), np.sqrt(gx ** 2 + gy ** 2).mean() / 255.0])


def extract(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.concatenate([color_features(img), lbp_features(gray), glcm_features(gray),
                           focus_features(gray)]).astype(np.float32)


FEATURE_GROUPS = {"color": slice(0, 38), "lbp": slice(38, 66), "glcm": slice(66, 74), "focus": slice(74, 76)}
