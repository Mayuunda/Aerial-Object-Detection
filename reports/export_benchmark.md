# Export benchmark

- Source checkpoint: `runs/detect/runs/yolo11s_896_3class_ft/weights/best.pt`
- Test split: `configs/data_3class.yaml`

| Backend | Precision | Recall | mAP50 | mAP50-95 | Inference ms | FPS | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pytorch-mps | 0.773 | 0.618 | 0.658 | 0.360 | 1.79 | 558.83 | 18.3 |
| onnx-cpu | 0.769 | 0.602 | 0.643 | 0.360 | 63.96 | 15.63 | 36.3 |

CoreML export was attempted in both modern and legacy formats, but `coremltools` failed on this checkpoint with `TypeError: only 0-dimensional arrays can be converted to Python scalars` during conversion. The ONNX export completed successfully.

## Raw JSON

```json
[
  {
    "backend": "pytorch-mps",
    "weights": "runs/detect/runs/yolo11s_896_3class_ft/weights/best.pt",
    "precision": "0.773",
    "recall": "0.618",
    "mAP50": "0.658",
    "mAP50-95": "0.360",
    "inference_ms": "1.79",
    "fps": "558.83",
    "size_mb": "18.3"
  },
  {
    "backend": "onnx-cpu",
    "weights": "runs/detect/runs/yolo11s_896_3class_ft/weights/best.onnx",
    "precision": "0.769",
    "recall": "0.602",
    "mAP50": "0.643",
    "mAP50-95": "0.360",
    "inference_ms": "63.96",
    "fps": "15.63",
    "size_mb": "36.3"
  }
]
```
