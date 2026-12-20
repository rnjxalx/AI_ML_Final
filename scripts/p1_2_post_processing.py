"""키포인트를 영상별로 30fps로 변환한다. 원본 영상은 필요하지 않다."""
import csv
import hashlib
import json

import numpy as np

from utils.paths import BUILD, CLASSES, DATA
from utils.pose import resample


def read_splits():
    with (DATA / "splits.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    if len({r["clip"] for r in rows}) != len(rows):
        raise ValueError("한 영상이 여러 행에 나타납니다.")
    for r in rows:
        if (r["split"] not in {"train", "val", "test"} or r["use"] not in {"0", "1"}
                or r["class_id"] != CLASSES[labels[r["action"]]]):
            raise ValueError(f"분할표 또는 라벨 오류 {r}")
    return rows


def main():
    output = BUILD / "processed"
    output.mkdir(parents=True, exist_ok=True)
    fingerprints = set()
    for r in read_splits():
        clip, split = r["clip"], r["split"]
        folder = DATA / "test_keypoints" if split == "test" else DATA / "raw_keypoints" / split
        path = folder / r["class_id"] / f"{clip}.npz"
        with np.load(path, allow_pickle=False) as pose:
            xyz = pose["world_xyz"]
            fingerprint = hashlib.sha256(xyz.tobytes()).digest()
            if fingerprint in fingerprints:
                raise ValueError(f"중복 좌표 {clip}")
            fingerprints.add(fingerprint)
            if r["use"] == "0":
                continue
            values, _ = resample(xyz, pose["timestamp"], pose["detected_mask"])
        np.save(output / f"{clip}.npy", values)
    print(f"{len(fingerprints)} clips checked. Output: {output}")


if __name__ == "__main__":
    main()
