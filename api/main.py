from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.inference import list_models, predict_image
from api.schemas import InferenceResponse, ModelInfo

app = FastAPI(title="Aerial Object Detection API")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models", response_model=list[ModelInfo])
def models() -> list[ModelInfo]:
    return list_models()


@app.post("/infer/image", response_model=InferenceResponse)
def infer_image(
    file: Annotated[UploadFile, File()],
    model_id: Annotated[str, Form()] = "merged-3class",
    confidence: Annotated[float, Form(ge=0, le=1)] = 0.25,
    iou: Annotated[float, Form(ge=0, le=1)] = 0.45,
) -> InferenceResponse:
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Choose an image up to 15 MB.")
    return predict_image(
        content=content,
        filename=file.filename or "upload",
        model_id=model_id,
        confidence=confidence,
        iou=iou,
    )
