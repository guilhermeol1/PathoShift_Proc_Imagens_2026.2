"""Análise inicial: distribuição de classes, dimensões, exemplos, cor e foco.

Saída: figures/eda_*.png e results/eda_stats.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pathoshift import perturb, preprocess
from pathoshift.data import CLASSES, PROJECT_ROOT, data_root, load_manifest, read_rgb

FIG = PROJECT_ROOT / "figures"
RES = PROJECT_ROOT / "results"


def image_stats(path):
    full = data_root() / path
    img = read_rgb(path)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return {"h": img.shape[0], "w": img.shape[1], "c": img.shape[2], "bytes": full.stat().st_size,
            "L_mean": lab[:, 0].mean() * 100 / 255, "a_mean": lab[:, 1].mean() - 128, "b_mean": lab[:, 2].mean() - 128,
            "S_mean": hsv[:, 1].mean() / 255, "lap_var": float(cv2.Laplacian(gray, cv2.CV_64F).var())}


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    tr, va = load_manifest("train"), load_manifest("validation")
    df = pd.concat([tr, va], ignore_index=True)
    st = pd.DataFrame(Parallel(n_jobs=-1, batch_size=64)(delayed(image_stats)(p) for p in df.path))
    df = pd.concat([df, st], axis=1)

    summary = {
        "n_train": len(tr), "n_validation": len(va),
        "per_class_train": tr.label.value_counts().sort_index().to_dict(),
        "per_class_validation": va.label.value_counts().sort_index().to_dict(),
        "shapes": df.groupby(["h", "w", "c"]).size().rename("n").reset_index().to_dict("records"),
        "overlap_train_validation": int(len(set(tr.image_id) & set(va.image_id))),
        "per_class_means": df.groupby("label")[["L_mean", "a_mean", "b_mean", "S_mean", "lap_var"]].mean().round(3).to_dict("index"),
    }
    (RES / "eda_stats.json").write_text(json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))

    # 1) Exemplos por classe (4 por classe, do treino)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(4, 9, figsize=(13.5, 6.4))
    for j, c in enumerate(CLASSES):
        sub = tr[tr.label == c]
        for i, k in enumerate(rng.choice(len(sub), 4, replace=False)):
            ax = axes[i, j]
            ax.imshow(read_rgb(sub.path.iloc[k]))
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(c, fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG / "eda_examples.png", dpi=110)
    plt.close()

    # 2) Cor e foco por classe (boxplots)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, col, title in zip(axes, ["L_mean", "a_mean", "S_mean", "lap_var"],
                              ["Luminosidade L* média", "a* médio (verde-vermelho)", "Saturação média (HSV)",
                               "Variância do Laplaciano (foco)"]):
        data = [df.loc[df.label == c, col].values for c in CLASSES]
        ax.boxplot(data, tick_labels=CLASSES, showfliers=False)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelrotation=60, labelsize=8)
        if col == "lap_var":
            ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig(FIG / "eda_color_focus.png", dpi=110)
    plt.close()

    # 3) Distribuição de classes
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(CLASSES))
    ax.bar(x - 0.2, [summary["per_class_train"][c] for c in CLASSES], 0.4, label="treino")
    ax.bar(x + 0.2, [summary["per_class_validation"][c] for c in CLASSES], 0.4, label="validação")
    ax.set_xticks(x, CLASSES)
    ax.legend()
    ax.set_title("Imagens por classe")
    plt.tight_layout()
    plt.savefig(FIG / "eda_class_distribution.png", dpi=110)
    plt.close()

    # 4) Perturbações oficiais e efeito do pré-processamento numa mesma imagem
    rb = load_manifest("robustness")
    row0 = rb.iloc[0]
    img = read_rgb(row0.path)
    cols = [("original", img)]
    for fam in perturb.FAMILIES:
        r = rb[rb.perturbation == fam].iloc[0]
        cols.append((f"{fam}\n{r.parameters}", perturb.apply(img, fam, perturb.parse_params(r.parameters), int(r.seed))))
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for j, (title, im) in enumerate(cols):
        axes[0, j].imshow(im)
        axes[0, j].set_title(title, fontsize=9)
        axes[1, j].imshow(preprocess.apply(im, "lab_norm+denoise"))
        axes[1, j].set_title("após lab_norm+denoise", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG / "eda_perturbations.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    main()
