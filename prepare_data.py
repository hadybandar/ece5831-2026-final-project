"""Download GTSRB and convert it to cropped, resized NumPy arrays.

Output: data/gtsrb_<size>.npz with x_train, y_train, track_train, x_test, y_test.
Images are cropped to the annotated ROI before resizing.
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"
ARCHIVES = [
    "GTSRB_Final_Training_Images.zip",
    "GTSRB_Final_Test_Images.zip",
    "GTSRB_Final_Test_GT.zip",
]
DATA_DIR = Path(__file__).parent / "data"


def download_and_extract():
    raw = DATA_DIR / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        zip_path = raw / name
        if not zip_path.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", zip_path)
        marker = raw / (name + ".extracted")
        if not marker.exists():
            print(f"Extracting {name} ...")
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(raw)
            marker.touch()
    return raw


def load_image(path, row, size):
    img = Image.open(path).convert("RGB")
    img = img.crop((row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"] + 1, row["Roi.Y2"] + 1))
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def load_train(raw, size):
    xs, ys, tracks = [], [], []
    for class_dir in sorted((raw / "GTSRB/Final_Training/Images").iterdir()):
        class_id = int(class_dir.name)
        gt = pd.read_csv(class_dir / f"GT-{class_dir.name}.csv", sep=";")
        for _, row in gt.iterrows():
            xs.append(load_image(class_dir / row["Filename"], row, size))
            ys.append(class_id)
            # Filenames are <track>_<frame>.ppm; one track = one physical sign.
            tracks.append(class_id * 1000 + int(row["Filename"].split("_")[0]))
    return np.stack(xs), np.array(ys, dtype=np.int64), np.array(tracks, dtype=np.int64)


def load_test(raw, size):
    gt = pd.read_csv(raw / "GT-final_test.csv", sep=";")
    img_dir = raw / "GTSRB/Final_Test/Images"
    xs = [load_image(img_dir / row["Filename"], row, size) for _, row in gt.iterrows()]
    return np.stack(xs), gt["ClassId"].to_numpy(dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=32)
    args = parser.parse_args()

    out = DATA_DIR / f"gtsrb_{args.size}.npz"
    if out.exists():
        print(f"{out} already exists")
        return

    raw = download_and_extract()
    x_train, y_train, track_train = load_train(raw, args.size)
    x_test, y_test = load_test(raw, args.size)
    np.savez_compressed(out, x_train=x_train, y_train=y_train, track_train=track_train,
                        x_test=x_test, y_test=y_test)
    print(f"Saved {out}: train {x_train.shape}, test {x_test.shape}")


if __name__ == "__main__":
    main()
