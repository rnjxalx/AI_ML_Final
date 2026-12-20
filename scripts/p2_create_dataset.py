"""분할표를 먼저 적용하고 각 영상 안에서만 구간을 만든다."""
import numpy as np

from scripts.p1_2_post_processing import read_splits
from utils.paths import BUILD, CLASSES
from utils.pose import make_windows


def main():
    rows = read_splits()
    for split in ("train", "val", "test"):
        xs, ys, ids = [], [], []
        for row in rows:
            if row["split"] != split or row["use"] != "1":
                continue
            clip = row["clip"]
            xyz = np.load(BUILD / "processed" / f"{clip}.npy", allow_pickle=False)
            x = make_windows(xyz)
            xs.append(x)
            ys.extend([CLASSES.index(row["class_id"])] * len(x))
            ids.extend([clip] * len(x))
        if set(ys) != set(range(len(CLASSES))):
            raise ValueError(f"{split}에 누락된 동작이 있습니다.")
        values = np.concatenate(xs)
        np.savez_compressed(BUILD / f"{split}.npz", x=values, y=np.array(ys, np.int64), clip=ids)
        print(f"{split:5} | {len(xs):2} videos | {values.shape}")


if __name__ == "__main__":
    main()
