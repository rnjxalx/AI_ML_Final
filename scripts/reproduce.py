"""원본 영상 없이 입력 생성, 학습, 평가 및 연속 동작 판정을 차례로 실행한다."""
import argparse
import subprocess
import sys

from utils.paths import BUILD, ROOT


def run(module, *arguments):
    print(f"\n--- {module} ---", flush=True)
    subprocess.run([sys.executable, "-m", f"scripts.{module}", *arguments], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    folder = BUILD / f"seed{args.seed}"
    weights = folder / "M_epoch30_mlp.pth"
    run("p1_2_post_processing")
    run("p2_create_dataset")
    run("p3_train_mlp", "--seed", str(args.seed))
    run("p4_predict", "--checkpoint", str(weights), "--out", str(folder / "evaluation"))
    run("demo", "--checkpoint", str(weights))
