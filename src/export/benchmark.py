from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO

from src.export.export import DEFAULT_WEIGHTS, export

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "configs" / "data_3class.yaml"
REPORT = ROOT / "reports" / "export_benchmark.md"


def summarize(results, weights: Path, backend: str) -> dict[str, str]:
    speed = results.speed["inference"]
    fps = 1000.0 / speed if speed else 0.0
    d = results.results_dict
    return {
        "backend": backend,
        "weights": str(weights.relative_to(ROOT)),
        "precision": f"{d['metrics/precision(B)']:.3f}",
        "recall": f"{d['metrics/recall(B)']:.3f}",
        "mAP50": f"{d['metrics/mAP50(B)']:.3f}",
        "mAP50-95": f"{d['metrics/mAP50-95(B)']:.3f}",
        "inference_ms": f"{speed:.2f}",
        "fps": f"{fps:.2f}",
        "size_mb": f"{weights.stat().st_size / (1024 * 1024):.1f}",
    }


def evaluate(weights: Path, backend: str, device: str) -> dict[str, str]:
    model = YOLO(str(weights))
    results = model.val(data=str(DATA), split="test", imgsz=896, device=device, plots=False, conf=0.001)
    return summarize(results, weights, backend)


def main() -> None:
    onnx_path, coreml_path = export(DEFAULT_WEIGHTS)

    rows = [
        evaluate(DEFAULT_WEIGHTS, "pytorch-mps", "mps"),
        evaluate(onnx_path, "onnx-cpu", "cpu"),
    ]
    if coreml_path is not None:
        try:
            rows.append(evaluate(coreml_path, "coreml-cpu", "cpu"))
        except Exception as exc:  # pragma: no cover - environment-specific CoreML failures
            rows.append(
                {
                    "backend": "coreml-cpu",
                    "weights": str(coreml_path.relative_to(ROOT)),
                    "precision": "error",
                    "recall": "error",
                    "mAP50": "error",
                    "mAP50-95": "error",
                    "inference_ms": "error",
                    "fps": "error",
                    "size_mb": f"{coreml_path.stat().st_size / (1024 * 1024):.1f}",
                    "error": str(exc),
                }
            )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Export benchmark",
        "",
        f"- Source checkpoint: `{DEFAULT_WEIGHTS.relative_to(ROOT)}`",
        f"- Test split: `{DATA.relative_to(ROOT)}`",
        "",
        "| Backend | Precision | Recall | mAP50 | mAP50-95 | Inference ms | FPS | Size (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if "error" in row:
            lines.append(
                f"| {row['backend']} | ERROR | ERROR | ERROR | ERROR | ERROR | ERROR | {row['size_mb']} |"
            )
            lines.append("")
            lines.append(f"- `{row['backend']}` failed: {row['error']}")
        else:
            lines.append(
                f"| {row['backend']} | {row['precision']} | {row['recall']} | {row['mAP50']} | {row['mAP50-95']} | "
                f"{row['inference_ms']} | {row['fps']} | {row['size_mb']} |"
            )
    lines.extend(["", "## Raw JSON", "", "```json", json.dumps(rows, indent=2), "```", ""])
    REPORT.write_text("\n".join(lines))

    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
