from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .types import Box

OCR_MODEL_ID = "l0wgear/manga-ocr-2025-onnx"


def load_ocr_model():
    from optimum.onnxruntime import ORTModelForVision2Seq
    from transformers import TrOCRProcessor

    processor = TrOCRProcessor.from_pretrained(OCR_MODEL_ID, use_fast=False)
    model = ORTModelForVision2Seq.from_pretrained(
        OCR_MODEL_ID,
        use_cache=False,
        encoder_file_name="encoder_model.onnx",
        decoder_file_name="decoder_model.onnx",
    )
    return processor, model


def crop_box(image_bgr: np.ndarray, box: Box, padding: int = 5) -> Image.Image:
    height, width = image_bgr.shape[:2]
    crop = image_bgr[
        max(0, box.y1 - padding) : min(height, box.y2 + padding),
        max(0, box.x1 - padding) : min(width, box.x2 + padding),
    ]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def recognize_crop(processor, model, crop: Image.Image) -> str:
    pixel_values = processor(images=crop, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].replace(" ", "")
