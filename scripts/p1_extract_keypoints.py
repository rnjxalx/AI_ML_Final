"""선택 단계. 새 로컬 영상 한 편에서 예측용 포즈를 추출한다."""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from utils.paths import BUILD


def extract(video, out):
    if out.exists():
        raise FileExistsError(f"다른 출력 경로를 지정하세요. {out}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없습니다. {video}")
    poses, times, detected = [], [], []
    try:
        with mp.solutions.pose.Pose(model_complexity=2, static_image_mode=False,
                                    smooth_landmarks=True, enable_segmentation=False,
                                    min_detection_confidence=.5, min_tracking_confidence=.5) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                joints = result.pose_world_landmarks
                detected.append(joints is not None)
                poses.append([(p.x, -p.y, p.z) for p in joints.landmark]
                             if joints is not None else np.full((33, 3), np.nan))
    finally:
        cap.release()
    if not times or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("프레임 시각을 확인하세요.")
    if sum(detected) < 2:
        raise ValueError("사람을 검출한 프레임이 두 개 미만입니다.")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, timestamp=times, world_xyz=poses, detected_mask=detected)
    print(f"{sum(detected)}/{len(times)} frames detected. Output: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=BUILD / "new_pose.npz")
    args = parser.parse_args()
    extract(args.video, args.out)
