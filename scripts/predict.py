"""Treina a configuração escolhida e gera os CSVs de predição no contrato oficial.

Uso:
  python scripts/predict.py --config baseline
  python scripts/predict.py --config proposal

As configurações vêm de results/selection.json (gerado por run_experiments.py).
Saída em outputs/<config>/:
  predictions_validation.csv, predictions_robustness.csv  (contrato da Seção 11.2)
  details_validation.csv, details_robustness.csv          (rótulo, perturbação, probabilidades)
  model.joblib, timing.json
A configuração `proposal` também é copiada para a raiz do projeto (entrega).
"""
import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from pathoshift.data import PROJECT_ROOT
from pathoshift.pipeline import build_set, features_for, make_model, set_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["baseline", "proposal"], required=True)
    args = ap.parse_args()

    cfg = json.loads((PROJECT_ROOT / "results" / "selection.json").read_text())[args.config]
    out = PROJECT_ROOT / "outputs" / args.config
    out.mkdir(parents=True, exist_ok=True)
    print("config:", cfg, flush=True)

    # Treino (features do treino vêm do cache gerado em run_experiments.py)
    prep = cfg["preprocessing"]
    X = set_features("train")[prep]
    Y = build_set("train").label.values
    if cfg["augmentation"]:
        X = np.concatenate([X, set_features("train_aug")[prep]])
        Y = np.concatenate([Y, build_set("train_aug").label.values])
    t = time.time()
    model = make_model(cfg["classifier"]).fit(X, Y)
    timing = {"train_seconds": round(time.time() - t, 1), "train_samples": int(len(Y))}
    joblib.dump(model, out / "model.joblib")

    # Inferência: lê as imagens, aplica perturbação (robustez) e pré-processamento, do zero.
    for split, fname in (("val", "validation"), ("robust", "robustness")):
        df = build_set(split)
        t = time.time()
        proba = model.predict_proba(features_for(df, prep))
        timing[f"inference_seconds_{fname}"] = round(time.time() - t, 1)
        classes = model.classes_
        idx = proba.argmax(1)
        pred = pd.DataFrame({"image_id": df.image_id, "predicted_label": classes[idx],
                             "confidence": proba[np.arange(len(df)), idx].round(6)})
        pred.to_csv(out / f"predictions_{fname}.csv", index=False, encoding="utf-8")
        det = pd.concat([df[["image_id", "path", "label", "perturbation", "parameters"]].reset_index(drop=True),
                         pred[["predicted_label", "confidence"]],
                         pd.DataFrame(proba, columns=[f"p_{c}" for c in classes])], axis=1)
        det.to_csv(out / f"details_{fname}.csv", index=False, encoding="utf-8")
        print(f"{fname}: acc={np.mean(det.label == det.predicted_label):.4f}", flush=True)

    timing.update({"cpu": platform.processor(), "machine": platform.machine(), "python": platform.python_version(),
                   "gpu": "nao utilizada"})
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2))

    if args.config == "proposal":
        for f in ("predictions_validation.csv", "predictions_robustness.csv"):
            shutil.copy(out / f, PROJECT_ROOT / f)


if __name__ == "__main__":
    main()
