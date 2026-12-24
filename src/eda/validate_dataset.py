from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "A Multi-Class UAV Military Object Detection Datase" / "dataset"


def main() -> None:
    for split in ("train", "Val", "test"):
        img_dir = DATASET / split / "images"
        lbl_dir = DATASET / split / "labels"
        images = [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        labels = {p.stem for p in lbl_dir.glob("*.txt")}
        image_names = {p.stem for p in images}
        print(split, "images=", len(images), "labels=", len(labels))
        print(
            split, "missing_labels=", len(image_names - labels), "orphan_labels=", len(labels - image_names)
        )


if __name__ == "__main__":
    main()
