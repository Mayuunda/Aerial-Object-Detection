from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "configs" / "data.yaml"


def evaluate(weights: str, data: Path = DATA) -> None:
    model = YOLO(weights)
    metrics = model.val(data=str(data), split="test", device="mps")
    print(metrics)


if __name__ == "__main__":
    evaluate(str(ROOT / "runs" / "yolo11s_640-2" / "weights" / "best.pt"))
