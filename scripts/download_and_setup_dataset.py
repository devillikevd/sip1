import os
import sys
import zipfile
import shutil
import gdown

DATA_DIR = os.path.join(os.getcwd(), "data")
LOL_DIR = os.path.join(DATA_DIR, "LOL")
os.makedirs(LOL_DIR, exist_ok=True)

ZIP_PATH = os.path.join(LOL_DIR, "LOLdataset.zip")
GDRIVE_ID = "157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB"

def main():
    print(f"=== LOL Dataset Setup for Academic Presentation ===")
    print(f"Target directory: {LOL_DIR}")
    
    # Check if already extracted
    our485_low = os.path.join(LOL_DIR, "our485", "low")
    our485_high = os.path.join(LOL_DIR, "our485", "high")
    eval15_low = os.path.join(LOL_DIR, "eval15", "low")
    eval15_high = os.path.join(LOL_DIR, "eval15", "high")
    
    if os.path.isdir(our485_low) and len(os.listdir(our485_low)) >= 485:
        print("LOL dataset already fully present and extracted!")
        return

    # Check if zip exists
    if not os.path.isfile(ZIP_PATH) or os.path.getsize(ZIP_PATH) < 100 * 1024 * 1024:
        print(f"Downloading LOL dataset archive from Google Drive ID: {GDRIVE_ID} ...")
        gdown.download(id=GDRIVE_ID, output=ZIP_PATH, quiet=False)

    if os.path.isfile(ZIP_PATH):
        print(f"Archive downloaded. Size: {round(os.path.getsize(ZIP_PATH) / (1024 * 1024), 2)} MB")
        print("Extracting archive into data/LOL ...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(LOL_DIR)
        print("Extraction complete!")
        
        # Check if extracted inside a subfolder
        for root, dirs, files in os.walk(LOL_DIR):
            if "our485" in dirs and root != LOL_DIR:
                src_our485 = os.path.join(root, "our485")
                dst_our485 = os.path.join(LOL_DIR, "our485")
                if not os.path.exists(dst_our485):
                    shutil.move(src_our485, dst_our485)
            if "eval15" in dirs and root != LOL_DIR:
                src_eval15 = os.path.join(root, "eval15")
                dst_eval15 = os.path.join(LOL_DIR, "eval15")
                if not os.path.exists(dst_eval15):
                    shutil.move(src_eval15, dst_eval15)

    print("=== Verification ===")
    if os.path.isdir(our485_low):
        print(f"our485/low pairs: {len(os.listdir(our485_low))}")
    if os.path.isdir(our485_high):
        print(f"our485/high pairs: {len(os.listdir(our485_high))}")
    if os.path.isdir(eval15_low):
        print(f"eval15/low pairs: {len(os.listdir(eval15_low))}")
    if os.path.isdir(eval15_high):
        print(f"eval15/high pairs: {len(os.listdir(eval15_high))}")

if __name__ == "__main__":
    main()
