from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    sample_dir = ROOT / "A Multi-Class UAV Military Object Detection Datase" / "dataset" / "train" / "images"
    samples = sorted(
        path for path in sample_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[:10]
    if not samples:
        raise FileNotFoundError(f"No images found in {sample_dir}")
    model = YOLO("yolo11n.pt")
    results = model.predict(source=[str(p) for p in samples], imgsz=640, device="mps", verbose=False)
    print(f"predicted on {len(results)} images")


if __name__ == "__main__":
    main()
