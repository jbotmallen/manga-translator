import numpy as np

from manga_translator.rendering import render_regions
from manga_translator.types import Box, RenderedRegion, TextRegion


def test_render_regions_returns_image_and_render_metadata():
    image = np.full((120, 200, 3), 255, dtype=np.uint8)
    regions = [
        TextRegion(
            id="t1",
            box=Box(20, 20, 180, 100),
            confidence=1.0,
            translated_text="Hello there!",
            bubble_id="b1",
        )
    ]

    rendered_image, metadata = render_regions(image, regions, font_path="C:/Windows/Fonts/arial.ttf")

    assert rendered_image.shape == image.shape
    assert rendered_image.dtype == image.dtype
    assert np.any(rendered_image != image)
    assert len(metadata) == 1
    assert isinstance(metadata[0], RenderedRegion)
    assert metadata[0].text_region_id == "t1"
    assert metadata[0].overflow is False


def test_render_regions_keeps_changed_pixels_inside_render_box_when_not_overflowing():
    image = np.full((160, 260, 3), 220, dtype=np.uint8)
    regions = [
        TextRegion(
            id="t1",
            box=Box(40, 40, 120, 80),
            confidence=1.0,
            translated_text="Fit",
            bubble_id="b1",
        )
    ]

    rendered_image, metadata = render_regions(image, regions, font_path="C:/Windows/Fonts/arial.ttf")

    assert rendered_image.shape == image.shape
    assert rendered_image.dtype == image.dtype
    assert metadata[0].overflow is False

    changed_y, changed_x = np.where(np.any(rendered_image != image, axis=2))
    assert changed_x.size > 0

    render_box = metadata[0].render_box
    assert changed_x.min() >= render_box.x1
    assert changed_x.max() < render_box.x2
    assert changed_y.min() >= render_box.y1
    assert changed_y.max() < render_box.y2


def test_render_regions_uses_emergency_small_font_for_long_translations():
    image = np.full((120, 160, 3), 255, dtype=np.uint8)
    regions = [
        TextRegion(
            id="t1",
            box=Box(20, 20, 140, 100),
            confidence=1.0,
            translated_text="I cannot afford to give it my all, so I have to put absolutely everything into this impossible situation.",
            bubble_id="b1",
        )
    ]

    _, metadata = render_regions(image, regions, font_path="C:/Windows/Fonts/arial.ttf")

    assert metadata[0].overflow is False
    assert metadata[0].font_size < 10
