"""Create a deterministic 450/35 train/val split from data/LOL/our485 (zero eval15 leakage)."""
import os
import random
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_LOW = os.path.join(ROOT, "data/LOL/our485/low")
SRC_HIGH = os.path.join(ROOT, "data/LOL/our485/high")
DST = os.path.join(ROOT, "data/LOL_split")


def main():
    files = sorted(f for f in os.listdir(SRC_LOW) if f.lower().endswith(".png"))
    rng = random.Random(42)
    shuffled = files[:]
    rng.shuffle(shuffled)
    val_files = set(shuffled[:35])
    train_files = [f for f in files if f not in val_files]

    for sub in ["train/low", "train/high", "val/low", "val/high"]:
        os.makedirs(os.path.join(DST, sub), exist_ok=True)

    for f in train_files:
        shutil.copy2(os.path.join(SRC_LOW, f), os.path.join(DST, "train/low", f))
        shutil.copy2(os.path.join(SRC_HIGH, f), os.path.join(DST, "train/high", f))
    for f in sorted(val_files):
        shutil.copy2(os.path.join(SRC_LOW, f), os.path.join(DST, "val/low", f))
        shutil.copy2(os.path.join(SRC_HIGH, f), os.path.join(DST, "val/high", f))

    print(f"Prepared LOL_split: {len(train_files)} train, {len(val_files)} val (held out from our485).")


if __name__ == "__main__":
    main()

