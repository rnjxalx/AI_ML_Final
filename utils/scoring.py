"""실습 30. 한 구간이 끝나면 3/4회 일치와 C02의 실제 수행을 함께 판정한다."""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Motion:
    # 모두 구간 내 0 기반 프레임. 수치는 연속 조건이 충족된 마지막 프레임이다.
    opened: Optional[int] = None
    bent: Optional[int] = None
    risen: Optional[int] = None
    moved: Optional[int] = None
    foot_peak: Optional[float] = None
    tracked: bool = False

    @property
    def reason(self):
        if not self.tracked:
            return "관절 확인 불가"
        if self.moved is not None:
            return "다리 움직임"
        if self.opened is None:
            return "양팔 벌리기 미확인"
        if self.bent is None:
            return "상체 숙이기 미확인"
        if self.risen is None:
            return "일어서기 미확인"
        return "통과"


def sustained(mask, frames, start=0):
    """start부터 조건이 연속 frames회 참이 된 첫 시점."""
    if len(mask) - start < frames:
        return None
    counts = np.convolve(mask[start:].astype(int), np.ones(frames, int), mode="valid")
    hits = np.flatnonzero(counts == frames)
    return int(start + hits[0] + frames - 1) if len(hits) else None


def check_motion(xy, world, visibility, detected, frame_size, fps=30):
    """고정 카메라. xy는 정규화 영상 좌표, world는 프로젝트의 Y축 위쪽 좌표."""
    n = len(detected)
    stable = max(2, round(0.1 * fps))
    if n < 3 * stable:
        return Motion()
    q = np.asarray(xy, dtype=float) * frame_size
    trunk = world[:, 11:13].mean(1) - world[:, 23:25].mean(1)
    feet = q[:, 27:33].reshape(n, 3, 2, 2).mean(1)  # 발목·뒤꿈치·발끝, 좌우 분리
    leg_vis = visibility[:, 27:33].reshape(n, 3, 2).max(1)
    joints = [0, 11, 12, 15, 16, 23, 24, 25, 26]
    valid = (detected.astype(bool) & np.isfinite(q[:, joints]).all((1, 2))
             & np.isfinite(trunk).all(1) & (visibility[:, joints] >= 0.10).all(1)
             & (leg_vis >= 0.08).all(1) & ((feet >= 0) & (feet < frame_size)).all((1, 2)))
    if valid.mean() < 0.90 or sustained(~valid, 2) is not None:
        return Motion()

    # 한 프레임 검출 공백만 보간한다. 관찰이 불충분할 때는 점수를 주지 않는다.
    for i in np.flatnonzero(~valid):
        for a in (q, trunk, feet):
            a[i] = a[1] if i == 0 else a[-2] if i == n-1 else (a[i-1] + a[i+1]) / 2
    shoulder = q[:, 11:13].mean(1)
    hip = q[:, 23:25].mean(1)
    height = hip[:, 1] - shoulder[:, 1]
    scale = np.percentile(height, 80)
    width = np.median(np.abs(q[:, 11, 0] - q[:, 12, 0]))
    if min(scale, width) < 1:
        return Motion()

    # 구간 전체에서 제자리 이탈을 검사한다. 골반 기준 좌표만 쓰면 점프가 사라진다.
    foot_distance = np.linalg.norm(feet - np.median(feet, axis=0), axis=2) / scale
    knees = q[:, 25:27]
    delta = (knees - np.median(knees, axis=0)) / scale
    movement = (foot_distance > .25) | (np.abs(delta[:, :, 0]) > .25) | (delta[:, :, 1] < -.35)
    flags = [sustained(side, stable) for side in movement.T]
    moved = min((i for i in flags if i is not None), default=None)

    # 몸 양쪽으로 손목이 벌어져야 한다. 양팔을 한쪽으로 모은 경우는 제외한다.
    wrists = (q[:, 15:17, 0] - shoulder[:, None, 0]) / width
    tall = height / scale
    nose = (hip[:, 1] - q[:, 0, 1]) / scale
    forward = np.degrees(np.arctan2(-trunk[:, 2], trunk[:, 1]))
    spread = (wrists.min(1) < -.85) & (wrists.max(1) > .85) & (tall >= .90)
    opened = sustained(spread, stable)
    bent = risen = None
    if opened is not None:
        head = np.median(nose[opened-stable+1:opened+1])
        bend = (tall < .90) & (nose < head - .14) & (forward > 8)
        bent = sustained(bend, stable, opened + 1)
    if bent is not None:
        # 돌아오는 동안 갱신되는 최저점과 비교해 숙인 채로 끝나는 경우를 구분한다.
        bottom = np.minimum.accumulate(tall[bent:])
        low_head = np.minimum.accumulate(nose[bent:])
        up = ((tall[bent:] >= .93) & (tall[bent:] >= bottom + .09)
              & (nose[bent:] >= low_head + .12))
        offset = sustained(up, stable, 1)
        if offset is not None:
            risen = bent + offset
    return Motion(opened, bent, risen, moved, round(float(foot_distance.max()), 4), True)


def score_segment(label, start, end, events, motion=None):
    """events = [(추론 프레임, 예측 라벨), ...]. 30fps, 3프레임마다 새 추론 1회."""
    streak = best = 0
    previous = None
    hit = bonus = None
    for frame, prediction in events:
        if not start <= frame < end:
            continue
        if prediction == label:
            streak = streak + 1 if previous == frame - 3 else 1
            best = max(best, streak)
            if streak == 3 and hit is None:
                hit = frame
            if streak == 4 and bonus is None:
                bonus = frame
        else:
            streak = 0
        previous = frame
    reason = "통과" if hit is not None else "3회 연속 미달"
    final_hit, final_bonus = hit, bonus
    if label == "C02":
        if motion is None:
            raise ValueError("C02에는 해당 구간 전체의 관절 판정이 필요합니다.")
        if motion.reason != "통과":
            reason = motion.reason
        # 후보 일치 시각에 지급하지 않는다. 구간 후반의 발 이동도 반영한다.
        final_hit = end if reason == "통과" else None
        final_bonus = end if final_hit is not None and bonus is not None else None
    return dict(longest=best, hit=hit, bonus=bonus, final_hit=final_hit,
                final_bonus=final_bonus, reason=reason)
