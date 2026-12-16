"""
Download REAL labelled chest X-rays from MedMNIST (PneumoniaMNIST) - free, public.
https://medmnist.com/

Creates:
  data/images/normal_01.png ... and pneumonia_01.png ...   (used by the synthetic cases)
  data/labeled_images/<idx>_<label>.png + labels.csv     (used for image F1)

Run:  python scripts/download_samples.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medmnist import PneumoniaMNIST  # noqa: E402

CLASSES = {0: "normal", 1: "pneumonia"}


def main(n_labeled=40, size=224):
    ds = PneumoniaMNIST(split="test", download=True, size=size, root=str(ROOT / "data"))

    # 1) a few images for the synthetic cases
    images_dir = ROOT / "data" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    counts = {"normal": 0, "pneumonia": 0}
    for img, label in ds:
        name = CLASSES[int(label[0])]
        if counts[name] < 4:
            counts[name] += 1
            img.save(images_dir / f"{name}_{counts[name]:02d}.png")
        if all(c >= 4 for c in counts.values()):
            break

    # 2) a balanced labelled set for measuring image F1
    labeled_dir = ROOT / "data" / "labeled_images"
    labeled_dir.mkdir(parents=True, exist_ok=True)
    per_class, taken, rows = n_labeled // 2, {"normal": 0, "pneumonia": 0}, []
    for idx in range(len(ds) - 1, -1, -1):           # take from the END so they differ from step 1
        img, label = ds[idx]
        name = CLASSES[int(label[0])]
        if taken[name] < per_class:
            taken[name] += 1
            file = labeled_dir / f"{idx:04d}.png"     # no label in the file name (no cheating)
            img.save(file)
            rows.append({"file": file.name, "label": name})
        if all(t >= per_class for t in taken.values()):
            break
    with open(labeled_dir / "labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved case images to {images_dir} and {len(rows)} labelled images to {labeled_dir}")


if __name__ == "__main__":
    main()
