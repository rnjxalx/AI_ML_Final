"""한 동작을 분류하거나, 7개 연속 촬영본의 동작별 기본·보너스 판정을 재생한다."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from utils.model import load_model, predict
from utils.paths import BUILD, CLASSES, DATA, REFERENCE
from utils.pose import FPS, LENGTH, make_windows, resample
from utils.scoring import check_motion, score_segment


def classify(model, path):
    names = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as z:
        motion, _ = resample(z["world_xyz"], z["timestamp"], z["detected_mask"])
    x = make_windows(motion)
    raw, _ = predict(model, x, np.zeros(len(x), dtype=int))
    probs = raw.mean(axis=0)
    print(f"{len(x)} window(s) | video prediction")
    for i in probs.argsort()[::-1][:3]:
        name = next(label for label, idx in names.items() if idx == i)
        print(f"{CLASSES[i]}  {probs[i]:7.2%}  {name}")


def infer(model, pose):
    """추론 단계에는 정답 시간표가 들어가지 않는다. 긴 미검출 구간에서는 재시작한다."""
    mask, times = pose["detected_mask"], pose["timestamp"]
    if not np.allclose(times, np.arange(len(times))/FPS, atol=.0001):
        raise ValueError("연속 판정 데모에는 고정 30fps 좌표가 필요합니다.")
    valid = np.flatnonzero(mask)
    events = []
    for group in np.split(valid, np.flatnonzero(np.diff(valid) > 2) + 1):
        if not len(group) or group[-1] - group[0] + 1 < LENGTH:
            continue
        region = slice(group[0], group[-1]+1)
        xyz, grid = resample(pose["world_xyz"][region], times[region], mask[region],
                             preserve_regular=False)
        if len(grid) < LENGTH:
            continue
        x = make_windows(xyz, stride=3)
        _, probs = predict(model, x, np.zeros(len(x), dtype=int), lag=5)
        frames = np.rint(grid[LENGTH-1::3]*FPS).astype(int)
        events.extend((int(f), CLASSES[c]) for f, c in zip(frames, probs.argmax(1), strict=True))
    return events


def replay(model, take):
    with np.load(DATA / "demo" / f"take_{take}.npz", allow_pickle=False) as z:
        pose = dict(z)
    events = infer(model, pose)
    segments = json.loads((DATA / "demo/segments.json").read_text(encoding="utf-8"))
    rows = []
    for s in segments:
        a, b = s["video_start_frame"], s["video_end_frame_exclusive"]
        target = s["action_label"]
        if not 0 <= a < b <= len(pose["timestamp"]):
            raise ValueError("시간표가 연속 촬영 범위를 벗어났습니다.")
        motion = None
        if target == "C02":
            keys = ("image_xy", "world_xyz", "visibility", "detected_mask")
            motion = check_motion(*(pose[k][a:b] for k in keys), pose["frame_size"])
        result = score_segment(target, a, b, events, motion)
        rows.append(dict(take=take, segment=s["segment_id"], target=target,
                         streak=result["longest"], base=int(result["final_hit"] is not None),
                         bonus=int(result["final_bonus"] is not None), reason=result["reason"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REFERENCE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pose", type=Path, help="단일 동작 키포인트 .npz 파일")
    group.add_argument("--take", type=int, choices=range(1, 8), help="연속 촬영본 한 개만 상세 출력")
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = load_model(args.checkpoint)
    if args.pose:
        return classify(model, args.pose)
    rows = []
    for i in ([args.take] if args.take else range(1, 8)):
        part = replay(model, i)
        if args.take:
            for r in part:
                print(f"{r['segment']:02} {r['target']} | {r['streak']:2}회 연속 | "
                      f"기본 {r['base']} 보너스 {r['bonus']} | {r['reason']}")
        print(f"Take {i} | 기본 {sum(r['base'] for r in part)}/{len(part)} | "
              f"보너스 {sum(r['bonus'] for r in part)}/{len(part)}")
        rows.extend(part)
    print(f"전체 | 기본 {sum(r['base'] for r in rows)}/{len(rows)} | "
          f"보너스 {sum(r['bonus'] for r in rows)}/{len(rows)}")
    BUILD.mkdir(exist_ok=True)
    path = BUILD / (f"demo_{args.take}.csv" if args.take else "demo.csv")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
