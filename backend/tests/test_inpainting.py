import numpy as np
import cv2

from manga_translator.inpainting import clean_text_background, inpaint_text
from manga_translator.types import Box, BubbleRegion


def test_inpaint_text_uses_opencv_directly(monkeypatch):
    image = np.full((16, 16, 3), 255, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:8, 4:8] = 255
    sentinel = np.full_like(image, 31)

    monkeypatch.setattr(cv2, "inpaint", lambda image_bgr, mask_bgr, inpaintRadius, flags: sentinel)

    result = inpaint_text(image, mask)

    assert np.array_equal(result, sentinel)


def test_clean_text_background_inpaints_white_bubble_text_without_touching_other_interior(monkeypatch):
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    image[3:17, 3] = 0
    image[3:17, 16] = 0
    image[3, 3:17] = 0
    image[16, 3:17] = 0
    image[8:12, 8:12] = 128
    image[13:15, 13:15] = 128

    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[8:12, 8:12] = 255
    bubbles = [BubbleRegion(id="b1", box=Box(3, 3, 17, 17), confidence=0.95)]

    result = clean_text_background(image, mask, bubbles)

    assert tuple(result[10, 10]) == (255, 255, 255)
    assert tuple(result[14, 14]) == (128, 128, 128)
    assert tuple(result[3, 3]) == (0, 0, 0)
    assert tuple(result[13, 13]) == (128, 128, 128)


def test_clean_text_background_closes_small_gaps_in_text_mask(monkeypatch):
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    image[3:17, 3] = 0
    image[3:17, 16] = 0
    image[3, 3:17] = 0
    image[16, 3:17] = 0
    image[9, 9] = 128

    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[8, 8:11] = 255
    mask[9, 8] = 255
    mask[9, 10] = 255
    mask[10, 8:11] = 255
    bubbles = [BubbleRegion(id="b1", box=Box(3, 3, 17, 17), confidence=0.95)]

    result = clean_text_background(image, mask, bubbles)

    assert tuple(result[9, 9]) == (255, 255, 255)


def test_clean_text_background_removes_small_mask_specks(monkeypatch):
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    image[3:17, 3] = 0
    image[3:17, 16] = 0
    image[3, 3:17] = 0
    image[16, 3:17] = 0

    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[8:12, 8:12] = 255
    mask[13, 13] = 255
    bubbles = [BubbleRegion(id="b1", box=Box(3, 3, 17, 17), confidence=0.95)]

    seen_masks = []

    def fake_inpaint_text(image_bgr, mask_bgr):
        seen_masks.append(mask_bgr.copy())
        return image_bgr

    monkeypatch.setattr("manga_translator.inpainting.inpaint_text", fake_inpaint_text)

    result = clean_text_background(image, mask, bubbles)

    assert len(seen_masks) == 0
    assert tuple(result[13, 13]) == (255, 255, 255)


def test_clean_text_background_ignores_mask_outside_bubbles(monkeypatch):
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    image[1:4, 1:4] = 64
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[1:4, 1:4] = 255
    bubbles = [BubbleRegion(id="b1", box=Box(8, 8, 18, 18), confidence=0.95)]
    seen_masks = []

    def fake_inpaint_text(image_bgr, mask_bgr):
        seen_masks.append(mask_bgr.copy())
        result = image_bgr.copy()
        result[mask_bgr > 0] = 17
        return result

    monkeypatch.setattr("manga_translator.inpainting.inpaint_text", fake_inpaint_text)

    result = clean_text_background(image, mask, bubbles)

    assert len(seen_masks) == 0
    assert np.array_equal(result[1:4, 1:4], image[1:4, 1:4])


def test_clean_text_background_falls_back_when_region_is_not_white(monkeypatch):
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[3:7, 3:7] = 255
    bubbles = [BubbleRegion(id="b1", box=Box(1, 1, 9, 9), confidence=0.95)]
    sentinel = np.full_like(image, 77)

    monkeypatch.setattr("manga_translator.inpainting.inpaint_text", lambda image_bgr, mask: sentinel)

    result = clean_text_background(image, mask, bubbles)

    assert np.array_equal(result, sentinel)
