import os
import urllib.request
import json

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "data", "benchmarks")

def download_folder_from_gh(owner, repo, folder_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{folder_path}"
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(api_url, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            items = json.loads(resp.read().decode())
    except Exception as e:
        print(f"Error fetching directory {folder_path}: {e}")
        return 0

    downloaded = 0
    for item in items:
        if item.get("type") == "file":
            name = item["name"]
            dl_url = item["download_url"]
            dest = os.path.join(out_dir, name)
            if not os.path.exists(dest) or os.path.getsize(dest) == 0:
                print(f"Downloading {name}...")
                dl_req = urllib.request.Request(dl_url, headers=headers)
                with urllib.request.urlopen(dl_req) as dl_resp, open(dest, "wb") as f:
                    f.write(dl_resp.read())
            downloaded += 1
    print(f"Successfully synced {downloaded} files to {out_dir}")
    return downloaded

if __name__ == "__main__":
    print("=== Downloading Real-World Benchmark Datasets (LIME & DICM) ===")
    lime_dir = os.path.join(BENCH_DIR, "LIME")
    dicm_dir = os.path.join(BENCH_DIR, "DICM")
    
    download_folder_from_gh("Li-Chongyi", "Zero-DCE", "Zero-DCE_code/data/test_data/LIME", lime_dir)
    download_folder_from_gh("Li-Chongyi", "Zero-DCE", "Zero-DCE_code/data/test_data/DICM", dicm_dir)
    print("Benchmark datasets download finished!")
