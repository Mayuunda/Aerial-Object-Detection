from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "A Multi-Class UAV Military Object Detection Datase" / "dataset"
SPLITS = ("train", "Val", "test")
CLASSES = ("tank", "drone", "people", "soldier")


def parse_labels(path: Path) -> list[list[float]]:
    rows: list[list[float]] = []
    with path.open() as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) == 5:
                rows.append([float(x) for x in parts])
    return rows


def main() -> None:
    img_counts = {}
    label_counts = {}
    class_counts = Counter()
    resolutions = Counter()
    boxes_per_image: list[int] = []
    area_bins = Counter()
    cooccur = defaultdict(Counter)

    for split in SPLITS:
        img_dir = DATASET / split / "images"
        lbl_dir = DATASET / split / "labels"
        images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        labels = sorted(lbl_dir.glob("*.txt"))
        img_counts[split] = len(images)
        label_counts[split] = len(labels)

        for img_path in images:
            with Image.open(img_path) as im:
                resolutions[im.size] += 1
            label_path = lbl_dir / f"{img_path.stem}.txt"
            rows = parse_labels(label_path) if label_path.exists() else []
            boxes_per_image.append(len(rows))
            seen = set()
            for cls, _, _, w, h in rows:
                class_counts[int(cls)] += 1
                area = w * h
                if area < (32 / 640) ** 2:
                    area_bins["small"] += 1
                elif area < (96 / 640) ** 2:
                    area_bins["medium"] += 1
                else:
                    area_bins["large"] += 1
                seen.add(int(cls))
            for a in seen:
                for b in seen:
                    if a != b:
                        cooccur[a][b] += 1

    print("splits:", img_counts, label_counts)
    print("class_counts:", {CLASSES[i]: class_counts[i] for i in range(len(CLASSES))})
    print("resolution_modes:", resolutions.most_common(10))
    if not boxes_per_image:
        raise ValueError(f"No images found in {DATASET}")
    print("boxes_per_image_mean:", sum(boxes_per_image) / len(boxes_per_image))
    print("boxes_per_image_max:", max(boxes_per_image))
    print("area_bins:", dict(area_bins))
    print("cooccurrence:")
    for i, name in enumerate(CLASSES):
        print(name, {CLASSES[j]: cooccur[i][j] for j in range(len(CLASSES)) if cooccur[i][j]})


if __name__ == "__main__":
    main()
