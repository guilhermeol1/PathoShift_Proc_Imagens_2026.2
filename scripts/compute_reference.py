"""Calcula a referência LAB do conjunto de treino."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from joblib import Parallel, delayed

from pathoshift.data import PROJECT_ROOT, load_manifest, read_rgb


def stats(path):
    """Média e desvio LAB de uma imagem."""
    lab = cv2.cvtColor(read_rgb(path), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return np.concatenate([lab.mean(0), lab.std(0)])


def main():
    df = load_manifest("train")
    s = np.stack(Parallel(n_jobs=-1, batch_size=64)(delayed(stats)(p) for p in df.path))
    ref = {"mean": s[:, :3].mean(0).tolist(), "std": s[:, 3:].mean(0).tolist(), "n_images": len(df),
           "source": "train.csv (media das medias e dos desvios por imagem, LAB OpenCV uint8)"}
    out = PROJECT_ROOT / "results" / "lab_reference.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(ref, indent=2))
    print(json.dumps(ref, indent=2))


if __name__ == "__main__":
    main()
