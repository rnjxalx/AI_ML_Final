"""검증과 테스트를 분리하여 구간별 및 영상별 성능을 기록한다."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from utils.model import load_model, predict
from utils.paths import BUILD, CLASSES, REFERENCE


def score(y, predicted):
    n = len(CLASSES)
    counts = np.bincount(n*y + predicted, minlength=n*n).reshape(n, n)
    den = counts.sum(0) + counts.sum(1)
    f1 = np.divide(2 * counts.diagonal(), den, where=den > 0, out=np.zeros(n))
    hits = int(counts.trace())
    return dict(correct=hits, total=len(y), accuracy=hits/len(y), macro_f1=float(f1.mean())), counts


def evaluate(model, split, dest):
    with np.load(BUILD / f"{split}.npz", allow_pickle=False) as z:
        x, y, ids = z["x"], z["y"], z["clip"]
    raw, smooth = predict(model, x, ids)
    rows, truth, pooled = [], [], []
    for clip in np.unique(ids):
        keep = ids == clip
        labels = np.unique(y[keep])
        if len(labels) != 1:
            raise ValueError(f"{clip} has multiple labels")
        probs = raw[keep].mean(axis=0)
        truth.append(labels[0])
        pooled.append(probs.argmax())
        rows.append([clip, CLASSES[labels[0]], CLASSES[probs.argmax()], int(keep.sum()),
                     f"{probs.max():.6f}"])
    with (dest / f"{split}_videos.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["clip", "true", "predicted", "windows", "mean_probability"])
        writer.writerows(rows)
    summary = {}
    summary["raw_windows"], _ = score(y, raw.argmax(1))
    summary["windows"], matrix = score(y, smooth.argmax(1))
    summary["videos"], video_matrix = score(np.array(truth), np.array(pooled))
    for unit, metrics in summary.items():
        print(f"{split} {unit}: {metrics['correct']}/{metrics['total']} "
              f"({metrics['accuracy']:.2%}) | macro F1 {metrics['macro_f1']:.4f}")
    return summary, matrix, video_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, default=BUILD / "evaluation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    net = load_model(args.checkpoint)
    metrics, matrices = {}, {}
    for split in ("val", "test"):
        metrics[split], windows, videos = evaluate(net, split, args.out)
        matrices[split] = (windows, videos)
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    from utils.figures import draw_results
    draw_results(args.out, metrics, matrices)


if __name__ == "__main__":
    main()
