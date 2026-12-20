"""실제 촬영 시각에 맞춰 관절을 보간하고 D5 입력을 만든다."""
import numpy as np

FPS = 30
LENGTH = 30
STRIDE = 15
PAIRS = ((15, 16), (15, 7), (16, 8), (15, 23), (16, 24))


def resample(xyz, times, mask, *, preserve_regular=True):
    """시작과 끝의 미검출은 버리고, 양쪽 관찰값이 있는 한 프레임만 보간한다."""
    n = len(times)
    if (xyz.shape != (n, 33, 3) or mask.shape != (n,) or mask.dtype != bool
            or times.shape != (n,) or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all() or not np.isfinite(xyz[mask]).all()):
        raise ValueError("관절 배열, 검출 마스크 또는 시간 순서가 잘못되었습니다.")
    valid = np.flatnonzero(mask)
    if len(valid) < 2 or (np.diff(valid) > 2).any() or (np.diff(times[valid]) > .1).any():
        raise ValueError("유효한 관절이 부족하거나 긴 미검출 구간이 있습니다.")
    region = slice(valid[0], valid[-1] + 1)
    t = times[region]
    motion = xyz[region].copy()
    for i in np.flatnonzero(~mask[region]):
        weight = (t[i] - t[i-1]) / (t[i+1] - t[i-1])
        motion[i] = (1 - weight) * motion[i-1] + weight * motion[i+1]

    if preserve_regular and np.allclose(t, t[0] + np.arange(len(t))/FPS, atol=1e-9, rtol=0):
        return motion, t
    count = int(np.floor((t[-1] - t[0]) * FPS + 1e-9)) + 1
    grid = t[0] + np.arange(count) / FPS
    grid[-1] = min(grid[-1], t[-1])
    flat = motion.reshape(len(t), 99)
    values = np.column_stack([np.interp(grid, t, col) for col in flat.T])
    return values.reshape(count, 33, 3), grid


def make_windows(xyz, stride=STRIDE):
    """30프레임마다 관절 99열과 몸통 길이로 정규화한 거리 5열을 반환한다."""
    if len(xyz) < LENGTH:
        raise ValueError("한 구간에 30프레임이 필요합니다.")
    coords = np.asarray(xyz, dtype=np.float32)
    joints = coords.astype(np.float64)
    trunk = joints[:, 11:13].mean(1) - joints[:, 23:25].mean(1)
    scale = np.linalg.norm(trunk, axis=1, keepdims=True)
    if not np.isfinite(joints).all() or (scale < 1e-6).any():
        raise ValueError("유한한 좌표와 양수인 몸통 길이가 필요합니다.")
    a, b = np.array(PAIRS).T
    distances = np.linalg.norm(joints[:, a] - joints[:, b], axis=2) / scale
    features = np.column_stack([coords.reshape(-1, 99), distances.astype(np.float32)])
    return np.stack([features[i:i+LENGTH] for i in range(0, len(xyz)-LENGTH+1, stride)])
