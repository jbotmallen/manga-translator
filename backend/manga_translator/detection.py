from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .types import Box, BubbleRegion

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BACKEND_DIR / "models"
CTD_DIR = BACKEND_DIR / "lib" / "comic-text-detector"
BUBBLE_MODEL_REPO = "ogkalu/comic-speech-bubble-detector-yolov8m"
BUBBLE_MODEL_FILENAME = "comic-speech-bubble-detector.pt"
BUBBLE_MODEL_REVISION = "21d5af0a9c69bb522b9968d6cc915f898d71a264"
CTD_MODEL_PATH = CTD_DIR / "data" / "comictextdetector.pt"


def get_bubble_model_path() -> str:
    local_path = MODEL_DIR / BUBBLE_MODEL_FILENAME
    if local_path.exists():
        return str(local_path)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=BUBBLE_MODEL_REPO,
        filename=BUBBLE_MODEL_FILENAME,
        revision=BUBBLE_MODEL_REVISION,
        local_dir=str(MODEL_DIR),
    )


def detect_bubbles(image_path: str, conf: float = 0.25) -> list[BubbleRegion]:
    from ultralytics import YOLO, settings as ultralytics_settings

    if ultralytics_settings.get("sync", True):
        ultralytics_settings.update({"sync": False})

    model = YOLO(get_bubble_model_path())
    results = model(image_path, conf=conf, verbose=False)
    bubbles: list[BubbleRegion] = []

    if not results:
        return bubbles

    for index, detected_box in enumerate(results[0].boxes, start=1):
        x1, y1, x2, y2 = detected_box.xyxy[0].tolist()
        confidence = float(detected_box.conf[0])
        bubbles.append(
            BubbleRegion(
                id=f"b{index}",
                box=Box(int(x1), int(y1), int(x2), int(y2)),
                confidence=confidence,
            )
        )

    return bubbles


def generate_text_mask(image_bgr: np.ndarray, dilate_size: int = 7) -> np.ndarray:
    if str(CTD_DIR) not in sys.path:
        sys.path.insert(0, str(CTD_DIR))
    if not hasattr(np, "bool8"):
        np.bool8 = np.bool_
    if not hasattr(np, "float_"):
        np.float_ = np.float64

    from inference import TextDetector
    from utils.textmask import REFINEMASK_INPAINT

    detector = TextDetector(model_path=str(CTD_MODEL_PATH), input_size=1024, device="cpu", act="leaky")
    _, mask_refined, _ = detector(
        image_bgr,
        refine_mode=REFINEMASK_INPAINT,
        keep_undetected_mask=True,
    )
    mask_refined = cv2.morphologyEx(mask_refined, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    kernel_size = max(1, int(dilate_size))
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(mask_refined, kernel, iterations=1)
