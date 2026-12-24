from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "configs" / "data.yaml"


def train(
    model_name: str = "yolo11s.pt",
    data: Path = DATA,
    imgsz: int = 640,
    epochs: int = 100,
    batch: int = -1,
    cache: bool | str = False,
) -> None:
    model = YOLO(model_name)
    model.train(
        data=str(data),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device="mps",
        project=str(ROOT / "runs"),
        name=f"{Path(model_name).stem}_{imgsz}",
        patience=20,
        cache=cache,
        workers=4,
        resume=False,
    )


if __name__ == "__main__":
    train()
