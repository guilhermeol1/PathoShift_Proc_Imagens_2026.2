"""Ablação completa: classificador x pré-processamento x aumentação.

Avalia cada configuração em:
  - val     (validation.csv original)
  - valpert (validation.csv com perturbações sorteadas por NÓS, seeds próprias)
O robustness.csv oficial NÃO é usado aqui.

Regras fixadas antes de rodar:
  1. Baseline = sem pré-processamento, sem aumentação; classificador com maior
     F1-macro em val.
  2. Proposta = configuração com maior média de F1-macro entre val e valpert.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from pathoshift.data import PROJECT_ROOT
from pathoshift.pipeline import build_set, make_model, set_features
from pathoshift.preprocess import PREPROCESSINGS


def main():
    t0 = time.time()
    feats = {}
    for name in ("train", "train_aug", "val", "valpert"):
        ts = time.time()
        feats[name] = set_features(name, verbose=0)
        print(f"features {name}: {time.time() - ts:.0f}s", flush=True)
    y = {n: build_set(n).label.values for n in feats}
    fam_valpert = build_set("valpert").perturbation.values

    rows = []
    for clf in ("logreg", "hgb"):
        for prep in PREPROCESSINGS:
            for aug in (False, True):
                X = feats["train"][prep]
                Y = y["train"]
                if aug:
                    X = np.concatenate([X, feats["train_aug"][prep]])
                    Y = np.concatenate([Y, y["train_aug"]])
                ts = time.time()
                model = make_model(clf).fit(X, Y)
                fit_s = time.time() - ts
                row = {"classifier": clf, "preprocessing": prep, "augmentation": aug, "fit_seconds": round(fit_s, 1)}
                for split in ("val", "valpert"):
                    pred = model.predict(feats[split][prep])
                    row[f"{split}_acc"] = accuracy_score(y[split], pred)
                    row[f"{split}_f1"] = f1_score(y[split], pred, average="macro")
                    if split == "valpert":
                        for fam in np.unique(fam_valpert):
                            m = fam_valpert == fam
                            row[f"valpert_f1_{fam}"] = f1_score(y[split][m], pred[m], average="macro")
                row["mean_f1"] = (row["val_f1"] + row["valpert_f1"]) / 2
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    res = pd.DataFrame(rows)
    out = PROJECT_ROOT / "results"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "ablation.csv", index=False, float_format="%.4f")

    base_cands = res[(res.preprocessing == "none") & (~res.augmentation)]
    base = base_cands.sort_values("val_f1", ascending=False).iloc[0]
    prop = res.sort_values("mean_f1", ascending=False).iloc[0]
    sel = {
        "baseline": {"classifier": base.classifier, "preprocessing": "none", "augmentation": False},
        "proposal": {"classifier": prop.classifier, "preprocessing": prop.preprocessing,
                     "augmentation": bool(prop.augmentation)},
        "rule": "baseline: melhor val_f1 sem prep/aug; proposta: maior media(val_f1, valpert_f1)",
    }
    (out / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
