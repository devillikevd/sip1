"""Download LOL-v2 Real_captured and Synthetic test splits for cross-dataset evaluation."""
import os
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT, "data", "LOLv2")


def download_split(repo_id: str, target_dir: str, strip_input_r: bool = False):
    os.makedirs(target_dir, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=target_dir,
        allow_patterns=["Test/GT/*", "Test/Input/*"],
    )
    in_dir = os.path.join(target_dir, "Test", "Input")
    gt_dir = os.path.join(target_dir, "Test", "GT")
    in_files = sorted(f for f in os.listdir(in_dir) if f.lower().endswith((".png", ".jpg")))
    gt_files = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith((".png", ".jpg")))
    assert len(in_files) == len(gt_files) and len(in_files) > 0, (
        f"Unexpected file counts in {target_dir}: {len(in_files)} vs {len(gt_files)}"
    )
    if strip_input_r:
        for inf in in_files:
            expected_gt = inf[1:] if inf.startswith("r") else inf
            assert expected_gt in gt_files, f"Missing GT {expected_gt} for {inf}"
    else:
        assert in_files == gt_files, "Filename mismatch between Input and GT"
    print(f"Verified {repo_id} -> {target_dir} ({len(in_files)} test pairs)")


def main():
    download_split("okhater/lolv2-real", os.path.join(BASE_DIR, "Real_captured"), strip_input_r=False)
    download_split("okhater/lolv2-synthetic", os.path.join(BASE_DIR, "Synthetic"), strip_input_r=True)


if __name__ == "__main__":
    main()

