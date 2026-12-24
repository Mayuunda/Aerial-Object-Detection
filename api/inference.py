from __future__ import annotations

import io
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from fastapi import HTTPException
from PIL import Image, ImageOps
from ultralytics import YOLO

from api.schemas import Box, Detection, InferenceResponse, ModelInfo, Summary

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
prediction_lock = Lock()


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    description: str
    weights: Path
    image_size: int
    classes: tuple[str, ...]


MODEL_SPECS: dict[str, ModelSpec] = {
    "baseline-4class": ModelSpec(
        id="baseline-4class",
        label="Baseline 4-class",
        description="Detects tanks, drones, people and soldiers separately.",
        weights=ROOT / "runs" / "yolo11s_640-2" / "weights" / "best.pt",
        image_size=640,
        classes=("tank", "drone", "people", "soldier"),
    ),
    "merged-3class": ModelSpec(
        id="merged-3class",
        label="Merged 3-class",
        description="Detects tanks and drones. Groups people and soldiers as military personnel.",
        weights=ROOT / "runs" / "detect" / "runs" / "yolo11s_896_3class_ft" / "weights" / "best.pt",
        image_size=896,
        classes=("tank", "drone", "military_personnel"),
    ),
}


def list_models() -> list[ModelInfo]:
    return [to_model_info(spec) for spec in MODEL_SPECS.values()]


def to_model_info(spec: ModelSpec) -> ModelInfo:
    return ModelInfo(
        id=spec.id,
        label=spec.label,
        description=spec.description,
        image_size=spec.image_size,
        classes=list(spec.classes),
    )


def get_model_spec(model_id: str) -> ModelSpec:
    try:
        return MODEL_SPECS[model_id]
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}") from exc


@lru_cache(maxsize=len(MODEL_SPECS))
def load_model(model_id: str) -> YOLO:
    spec = get_model_spec(model_id)
    if not spec.weights.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"{spec.label} is unavailable. Try another model.",
        )
    return YOLO(str(spec.weights))


def predict_image(
    content: bytes,
    filename: str,
    model_id: str,
    confidence: float,
    iou: float,
) -> InferenceResponse:
    if not content:
        raise HTTPException(status_code=400, detail="Empty upload")

    spec = get_model_spec(model_id)

    try:
        with Image.open(io.BytesIO(content)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Choose a valid image.") from exc

    width, height = image.size
    # The cached YOLO predictor reuses mutable state across calls.
    with prediction_lock:
        model = load_model(model_id)
        started = time.perf_counter()
        result = model.predict(
            source=image,
            imgsz=spec.image_size,
            conf=confidence,
            iou=iou,
            device=DEVICE,
            verbose=False,
        )[0]
        elapsed_ms = (time.perf_counter() - started) * 1000.0

    detections: list[Detection] = []
    counts = {class_name: 0 for class_name in spec.classes}

    if result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.cpu().tolist()
        for (x1, y1, x2, y2), score, class_id in zip(boxes, confidences, class_ids, strict=True):
            idx = int(class_id)
            class_name = spec.classes[idx] if 0 <= idx < len(spec.classes) else f"class-{idx}"
            counts[class_name] = counts.get(class_name, 0) + 1
            detections.append(
                Detection(
                    class_id=idx,
                    class_name=class_name,
                    confidence=float(score),
                    box=Box(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                )
            )

    detections.sort(key=lambda item: item.confidence, reverse=True)
    average_confidence = sum(item.confidence for item in detections) / len(detections) if detections else 0.0
    max_confidence = detections[0].confidence if detections else 0.0
    top_label = detections[0].class_name if detections else None

    return InferenceResponse(
        model=to_model_info(spec),
        filename=filename,
        image_width=width,
        image_height=height,
        detections=detections,
        summary=Summary(
            total=len(detections),
            average_confidence=average_confidence,
            max_confidence=max_confidence,
            counts_by_class=counts,
            top_label=top_label,
        ),
        inference_ms=elapsed_ms,
    )
