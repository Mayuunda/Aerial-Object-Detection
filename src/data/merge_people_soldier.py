from __future__ import annotations

import shutil
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "A Multi-Class UAV Military Object Detection Datase" / "dataset"
DEST = SOURCE.with_name("dataset_3class")
SPLITS = ("train", "Val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_label_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    lines: list[str] = []
    with path.open() as fh:
        for number, raw in enumerate(fh, start=1):
            parts = raw.split()
            if not parts:
                continue
            if len(parts) != 5 or float(parts[0]) not in (0, 1, 2, 3):
                raise ValueError(f"Invalid label in {path} at line {number}")
            class_id = min(int(float(parts[0])), 2)
            lines.append(" ".join([str(class_id), *parts[1:]]))
    return lines


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def build_dataset(destination: Path) -> Counter:
    counts = Counter()
    for split in SPLITS:
        src_img_dir = SOURCE / split / "images"
        src_lbl_dir = SOURCE / split / "labels"
        dst_img_dir = destination / split / "images"
        dst_lbl_dir = destination / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = src_lbl_dir / f"{img_path.stem}.txt"
            dst_img_path = dst_img_dir / img_path.name
            dst_lbl_path = dst_lbl_dir / f"{img_path.stem}.txt"

            link_or_copy(img_path, dst_img_path)

            label_lines = parse_label_file(label_path)
            dst_lbl_path.write_text("".join(f"{line}\n" for line in label_lines))

            counts[(split, "images")] += 1
            counts[(split, "labels")] += 1
            counts[(split, "boxes")] += len(label_lines)

        if not counts[(split, "images")]:
            raise ValueError(f"No images found in {src_img_dir}")
    return counts


def main() -> None:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE}")

    # Build the full replacement before moving the previous dataset.
    with tempfile.TemporaryDirectory(dir=DEST.parent) as directory:
        staging = Path(directory) / "new"
        counts = build_dataset(staging)
        previous = None
        if DEST.exists():
            previous = Path(tempfile.mkdtemp(dir=DEST.parent)) / DEST.name
            DEST.rename(previous)
        try:
            staging.rename(DEST)
        except OSError:
            if previous:
                previous.rename(DEST)
                previous.parent.rmdir()
            raise
        if previous:
            shutil.rmtree(previous.parent)

    print(f"Created merged dataset at: {DEST}")
    for split in SPLITS:
        print(
            split,
            "images=",
            counts[(split, "images")],
            "labels=",
            counts[(split, "labels")],
            "boxes=",
            counts[(split, "boxes")],
        )


if __name__ == "__main__":
    main()
