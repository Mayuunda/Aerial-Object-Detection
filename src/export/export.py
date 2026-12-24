from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "runs" / "yolo11s_896_3class_ft" / "weights" / "best.pt"


def export(weights: str | Path = DEFAULT_WEIGHTS) -> tuple[Path, Path | None]:
    model = YOLO(str(weights))
    onnx_path = Path(model.export(format="onnx"))
    for format_name in ("coreml", "mlmodel"):
        try:
            return onnx_path, Path(model.export(format=format_name))
        except Exception as exc:
            print(f"{format_name} export failed: {exc}")
    return onnx_path, None


if __name__ == "__main__":
    export()
