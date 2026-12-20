"""경로는 저장소의 위치를 기준으로 정한다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUILD = ROOT / "build"
REFERENCE = ROOT / "checkpoints" / "M_epoch30_mlp.pth"
CLASSES = tuple(f"C{i:02}" for i in range(1, 16))
