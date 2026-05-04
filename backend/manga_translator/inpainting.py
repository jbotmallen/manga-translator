from __future__ import annotations

import cv2
import numpy as np

from .types import BubbleRegion


def inpaint_text(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return _inpaint_with_opencv(image_bgr, mask)


def _inpaint_with_opencv(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return cv2.inpaint(image_bgr, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)


def clean_text_background(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    bubbles: list[BubbleRegion] | None = None,
) -> np.ndarray:
    if not bubbles or not np.any(mask):
        return inpaint_text(image_bgr, mask)

    cleaned = image_bgr.copy()
    remaining_mask = mask.copy()
    height, width = image_bgr.shape[:2]

    for bubble in bubbles:
        bubble_mask = _bubble_interior_mask((height, width), bubble.box)
        if bubble_mask is None:
            continue
        bubble_text_mask = cv2.bitwise_and(remaining_mask, bubble_mask)
        if not np.any(bubble_text_mask):
            continue
        filtered_mask = _remove_small_contours(bubble_text_mask)
        if not np.any(filtered_mask):
            remaining_mask[bubble_text_mask > 0] = 0
            continue
        fill_mask = _refine_bubble_text_mask(filtered_mask, bubble_mask)
        if not np.any(fill_mask):
            remaining_mask[bubble_text_mask > 0] = 0
            continue
        if _is_white_bubble(image_bgr, bubble_mask):
            fill_color = _estimate_bubble_fill_color(cleaned, bubble_mask, fill_mask)
            cleaned[fill_mask > 0] = fill_color
        else:
            cleaned = inpaint_text(cleaned, fill_mask)
        remaining_mask[fill_mask > 0] = 0
        remaining_mask[bubble_text_mask > 0] = 0

    return cleaned


def _bubble_interior_mask(image_shape: tuple[int, int], box) -> np.ndarray | None:
    height, width = image_shape
    margin = max(2, int(min(box.width, box.height) * 0.08))
    x1 = max(0, box.x1 + margin)
    y1 = max(0, box.y1 + margin)
    x2 = min(width, box.x2 - margin)
    y2 = min(height, box.y2 - margin)
    if x2 <= x1 or y2 <= y1:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask


def _refine_bubble_text_mask(text_mask: np.ndarray, bubble_mask: np.ndarray) -> np.ndarray:
    filtered = _remove_small_contours(text_mask)
    closed = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    kernel = np.ones((3, 3), np.uint8)
    fill_mask = cv2.dilate(closed, kernel, iterations=1)
    return cv2.bitwise_and(fill_mask, bubble_mask)


def _estimate_bubble_fill_color(image_bgr: np.ndarray, bubble_mask: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    bubble_pixels = image_bgr[(bubble_mask > 0) & (fill_mask == 0)]
    if bubble_pixels.size == 0:
        return np.array([255, 255, 255], dtype=np.uint8)

    brightness = np.mean(bubble_pixels, axis=1)
    if float(np.mean(brightness >= 220)) >= 0.75:
        return np.array([255, 255, 255], dtype=np.uint8)

    return np.clip(np.median(bubble_pixels, axis=0), 0, 255).astype(np.uint8)


def _is_white_bubble(image_bgr: np.ndarray, bubble_mask: np.ndarray) -> bool:
    pixels = image_bgr[bubble_mask > 0]
    if pixels.size == 0:
        return False

    brightness = np.mean(pixels, axis=1)
    white_ratio = float(np.mean(brightness >= 220))
    return white_ratio >= 0.75


def _remove_small_contours(mask: np.ndarray, min_area: int = 4) -> np.ndarray:
    if not np.any(mask):
        return mask

    clean = np.zeros_like(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            cv2.drawContours(clean, [contour], -1, 255, thickness=cv2.FILLED)
    return clean
