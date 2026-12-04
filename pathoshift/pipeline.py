"""Montagem dos conjuntos, extração de features em paralelo (com cache) e modelos."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features, perturb, preprocess
from .data import PROJECT_ROOT, load_manifest, read_rgb

SEED = 42
CACHE_DIR = PROJECT_ROOT / "cache"

# Seeds base dos sorteios internos; disjuntas das seeds do robustness.csv (2026xxxx).
_AUG_SEED_BASE = 1_000_000
_VALPERT_SEED_BASE = 2_000_000


def build_set(name: str) -> pd.DataFrame:
    """Conjuntos de imagens (com a perturbação a aplicar em cada linha).

    train      train.csv original
    train_aug  train.csv, cada imagem com 1 perturbação sorteada (aumentação)
    val        validation.csv original
    valpert    validation.csv com perturbação sorteada (seleção interna de configuração)
    robust     robustness.csv oficial (somente avaliação final)
    """
    if name in ("train", "val"):
        return load_manifest("train" if name == "train" else "validation")
    if name == "robust":
        return load_manifest("robustness")
    base, seed0 = {"train_aug": ("train", _AUG_SEED_BASE), "valpert": ("validation", _VALPERT_SEED_BASE)}[name]
    df = load_manifest(base).copy()
    perts, params, seeds = [], [], []
    for i in range(len(df)):
        rng = np.random.default_rng(seed0 + i)
        fam, p = perturb.random_perturbation(rng)
        perts.append(fam)
        params.append(";".join(f"{k}={v:.4f}" for k, v in p.items()))
        seeds.append(str(seed0 + i))
    df["perturbation"], df["parameters"], df["seed"] = perts, params, seeds
    return df


def _row_features(path: str, pert: str, params: str, seed: str) -> np.ndarray:
    img = read_rgb(path)
    img = perturb.apply(img, pert, perturb.parse_params(params), int(seed))
    return np.stack([features.extract(preprocess.apply(img, p)) for p in preprocess.PREPROCESSINGS])


def set_features(name: str, n_jobs: int = -1, verbose: int = 0) -> dict[str, np.ndarray]:
    """Features de um conjunto para todos os pré-processamentos (cache em cache/)."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"feats_{name}.npz"
    if cache.exists():
        z = np.load(cache)
        return {p: z[p.replace("+", "_")] for p in preprocess.PREPROCESSINGS}
    df = build_set(name)
    rows = Parallel(n_jobs=n_jobs, batch_size=32, verbose=verbose)(
        delayed(_row_features)(r.path, r.perturbation, r.parameters, r.seed) for r in df.itertuples())
    arr = np.stack(rows)  # (N, n_prep, D)
    out = {p: arr[:, i] for i, p in enumerate(preprocess.PREPROCESSINGS)}
    np.savez_compressed(cache, **{p.replace("+", "_"): v for p, v in out.items()})
    return out


def _row_features_one(path: str, pert: str, params: str, seed: str, prep: str) -> np.ndarray:
    img = read_rgb(path)
    img = perturb.apply(img, pert, perturb.parse_params(params), int(seed))
    return features.extract(preprocess.apply(img, prep))


def features_for(df: pd.DataFrame, prep: str, n_jobs: int = -1) -> np.ndarray:
    """Features de um único pré-processamento, sem cache (usado na inferência final)."""
    rows = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(_row_features_one)(r.path, r.perturbation, r.parameters, r.seed, prep) for r in df.itertuples())
    return np.stack(rows)


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, random_state=SEED))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=SEED)
    raise ValueError(kind)
