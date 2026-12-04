"""Figuras e tabelas de resultados: matrizes de confusão, F1 por classe e por
perturbação, queda val->robustez, calibração e exemplos de acertos/erros.

Pré-requisito: outputs/baseline e outputs/proposal gerados por predict.py.
Saída: figures/res_*.png, results/summary.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from pathoshift import perturb
from pathoshift.data import CLASSES, PROJECT_ROOT, read_rgb

FIG = PROJECT_ROOT / "figures"
RES = PROJECT_ROOT / "results"
OUT = PROJECT_ROOT / "outputs"
CONFIGS = ["baseline", "proposal"]


def load(cfg, split):
    return pd.read_csv(OUT / cfg / f"details_{split}.csv")


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def main():
    FIG.mkdir(exist_ok=True)
    rob_manifest = pd.read_csv(PROJECT_ROOT / "manifests" / "robustness.csv", dtype=str).set_index("image_id")
    summary = {}
    d = {(c, s): load(c, s) for c in CONFIGS for s in ("validation", "robustness")}

    # Métricas principais
    for c in CONFIGS:
        v, r = d[(c, "validation")], d[(c, "robustness")]
        fv = f1_score(v.label, v.predicted_label, average="macro")
        fr = f1_score(r.label, r.predicted_label, average="macro")
        summary[c] = {
            "val_acc": float((v.label == v.predicted_label).mean()), "val_f1_macro": fv,
            "rob_acc": float((r.label == r.predicted_label).mean()), "rob_f1_macro": fr,
            "f1_drop_abs": fv - fr, "f1_drop_rel_pct": 100 * (fv - fr) / fv,
            "rob_f1_by_perturbation": {p: f1_score(g.label, g.predicted_label, average="macro")
                                      for p, g in r.groupby("perturbation")},
            "val_f1_by_class": dict(zip(CLASSES, f1_score(v.label, v.predicted_label, average=None, labels=CLASSES))),
            "rob_f1_by_class": dict(zip(CLASSES, f1_score(r.label, r.predicted_label, average=None, labels=CLASSES))),
            "val_ece": ece(v.confidence.values, (v.label == v.predicted_label).values),
            "rob_ece": ece(r.confidence.values, (r.label == r.predicted_label).values),
        }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Matrizes de confusão 2x2
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for i, c in enumerate(CONFIGS):
        for j, s in enumerate(("validation", "robustness")):
            df = d[(c, s)]
            cm = confusion_matrix(df.label, df.predicted_label, labels=CLASSES, normalize="true")
            ax = axes[i, j]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            for a in range(9):
                for b in range(9):
                    if cm[a, b] >= 0.01:
                        ax.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if cm[a, b] > 0.6 else "black")
            ax.set_xticks(range(9), CLASSES, rotation=45, fontsize=8)
            ax.set_yticks(range(9), CLASSES, fontsize=8)
            f1 = summary[c]["val_f1_macro" if s == "validation" else "rob_f1_macro"]
            ax.set_title(f"{c} — {s} (F1-macro {f1:.3f})", fontsize=10)
            ax.set_xlabel("predito"); ax.set_ylabel("real")
    plt.tight_layout()
    plt.savefig(FIG / "res_confusion.png", dpi=110)
    plt.close()

    # F1 por perturbação
    fams = ["none"] + perturb.FAMILIES
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(fams))
    for k, c in enumerate(CONFIGS):
        vals = [summary[c]["val_f1_macro"]] + [summary[c]["rob_f1_by_perturbation"][f] for f in perturb.FAMILIES]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=c)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, ["validação\n(sem pert.)", "brilho/\ncontraste", "JPEG q35", "desfoque\nσ=1.2", "ruído\nσ=12"])
    ax.set_ylabel("F1-macro"); ax.set_ylim(0, 1.05); ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "res_f1_by_perturbation.png", dpi=110)
    plt.close()

    # F1 por classe
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(9)
    for k, (c, s) in enumerate([(c, s) for c in CONFIGS for s in ("val", "rob")]):
        ax.bar(x + (k - 1.5) * 0.2, [summary[c][f"{s}_f1_by_class"][cl] for cl in CLASSES], 0.2, label=f"{c} {s}")
    ax.set_xticks(x, CLASSES); ax.set_ylim(0, 1.05); ax.set_ylabel("F1"); ax.legend(fontsize=7, ncol=4)
    plt.tight_layout()
    plt.savefig(FIG / "res_f1_by_class.png", dpi=110)
    plt.close()

    # Exemplos visuais: proposta na robustez (acertos confiantes e erros mais confiantes)
    r = d[("proposal", "robustness")]
    ok = r[r.label == r.predicted_label].sort_values("confidence", ascending=False).groupby("label").head(1).head(6)
    bad = r[r.label != r.predicted_label].sort_values("confidence", ascending=False).head(12)
    fig, axes = plt.subplots(3, 6, figsize=(14, 7.6))
    for ax, (_, row) in zip(axes.ravel(), pd.concat([ok, bad]).iterrows()):
        m = rob_manifest.loc[row.image_id]
        img = perturb.apply(read_rgb(m.source_image_path), m.perturbation, perturb.parse_params(m.parameters), int(m.seed))
        ax.imshow(img)
        good = row.label == row.predicted_label
        ax.set_title(f"{'OK' if good else 'ERRO'} real={row.label} pred={row.predicted_label}\n"
                     f"conf={row.confidence:.2f} {row.perturbation}", fontsize=7.5,
                     color="green" if good else "red")
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG / "res_examples_robustness.png", dpi=110)
    plt.close()

    # Pares de confusão mais comuns
    pairs = (r[r.label != r.predicted_label].groupby(["label", "predicted_label", "perturbation"]).size()
             .sort_values(ascending=False).head(12))
    pairs.to_csv(RES / "top_confusions_proposal_robustness.csv")
    print(pairs)

    # Calibração
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for c in CONFIGS:
        for s in ("validation", "robustness"):
            df = d[(c, s)]
            edges = np.linspace(0, 1, 11)
            b = np.digitize(df.confidence, edges[1:-1])
            corr = (df.label == df.predicted_label).values
            xs = [df.confidence.values[b == i].mean() for i in range(10) if (b == i).sum() > 10]
            ys = [corr[b == i].mean() for i in range(10) if (b == i).sum() > 10]
            ax.plot(xs, ys, marker="o", ms=3, label=f"{c} {s[:3]}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("confiança média"); ax.set_ylabel("acurácia"); ax.legend(fontsize=7)
    ax.set_title("Diagrama de confiabilidade", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / "res_calibration.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    main()
