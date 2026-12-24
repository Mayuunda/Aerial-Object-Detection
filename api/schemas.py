from __future__ import annotations

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    id: str
    label: str
    description: str
    image_size: int = Field(..., ge=1)
    classes: list[str]


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    box: Box


class Summary(BaseModel):
    total: int
    average_confidence: float = Field(..., ge=0.0, le=1.0)
    max_confidence: float = Field(..., ge=0.0, le=1.0)
    counts_by_class: dict[str, int]
    top_label: str | None


class InferenceResponse(BaseModel):
    model: ModelInfo
    filename: str
    image_width: int = Field(..., ge=1)
    image_height: int = Field(..., ge=1)
    detections: list[Detection]
    summary: Summary
    inference_ms: float = Field(..., ge=0.0)
