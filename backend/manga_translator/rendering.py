from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .layout import fit_text_to_box, line_height
from .types import Box, RenderedRegion, TextRegion


def render_regions(
    image_bgr: np.ndarray,
    regions: list[TextRegion],
    font_path: str | None = None,
) -> tuple[np.ndarray, list[RenderedRegion]]:
    image_rgb = np.ascontiguousarray(image_bgr[..., ::-1])
    pil_image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_image)
    rendered_regions: list[RenderedRegion] = []

    for region in regions:
        text = region.translated_text.strip()
        if not text:
            continue

        render_box = region.box.inset(0.12, 0.12)
        initial_layout = fit_text_to_box(text, render_box, draw, font_path=font_path)
        stroke_width = max(1, initial_layout.font_size // 14)
        draw_box = _inset_pixels(render_box, stroke_width)
        layout = _fit_stroked_text(text, draw_box, render_box, draw, font_path, stroke_width)
        overflow = layout.overflow or not _stroked_layout_fits(layout, render_box, draw, stroke_width)
        _draw_centered(draw, layout, stroke_width=stroke_width)
        rendered_regions.append(
            RenderedRegion(
                text_region_id=region.id,
                bubble_id=region.bubble_id,
                font_size=layout.font_size,
                lines=layout.lines,
                overflow=overflow,
                render_box=render_box,
            )
        )

    rendered_rgb = np.array(pil_image)
    rendered_bgr = np.ascontiguousarray(rendered_rgb[..., ::-1])
    return rendered_bgr, rendered_regions


def _inset_pixels(box: Box, pixels: int) -> Box:
    x1 = min(box.x1 + pixels, box.x2)
    y1 = min(box.y1 + pixels, box.y2)
    x2 = max(x1, box.x2 - pixels)
    y2 = max(y1, box.y2 - pixels)
    return Box(x1, y1, x2, y2)


def _fit_stroked_text(
    text: str,
    draw_box: Box,
    safe_box: Box,
    draw: ImageDraw.ImageDraw,
    font_path: str | None,
    stroke_width: int,
):
    max_size = 60
    min_size = 4
    while max_size >= min_size:
        layout = fit_text_to_box(
            text,
            draw_box,
            draw,
            font_path=font_path,
            min_size=min_size,
            max_size=max_size,
        )
        if layout.overflow or _stroked_layout_fits(layout, safe_box, draw, stroke_width):
            return layout
        max_size = layout.font_size - 1
    return layout


def _stroked_layout_fits(layout, box: Box, draw: ImageDraw.ImageDraw, stroke_width: int) -> bool:
    spacing = max(2, int(line_height(layout.font) * 0.25))
    total_height = 0
    for index, line in enumerate(layout.lines):
        bbox = draw.textbbox((0, 0), line, font=layout.font, stroke_width=stroke_width)
        if bbox[2] - bbox[0] > box.width:
            return False
        total_height += bbox[3] - bbox[1]
        if index:
            total_height += spacing
    return total_height <= box.height


def _draw_centered(draw: ImageDraw.ImageDraw, layout, stroke_width: int = 2) -> None:
    box = layout.content_box
    spacing = max(2, int(line_height(layout.font) * 0.25))
    line_boxes = [
        draw.textbbox((0, 0), line, font=layout.font, stroke_width=stroke_width)
        for line in layout.lines
    ]
    line_heights = [bbox[3] - bbox[1] for bbox in line_boxes]
    text_block_height = sum(line_heights) + max(0, len(layout.lines) - 1) * spacing
    y = box.y1 + (box.height - text_block_height) / 2

    for line, bbox, text_height in zip(layout.lines, line_boxes, line_heights):
        text_width = bbox[2] - bbox[0]
        x = box.x1 + (box.width - text_width) / 2 - bbox[0]
        draw.text(
            (x, y - bbox[1]),
            line,
            fill=(0, 0, 0),
            font=layout.font,
            stroke_width=stroke_width,
            stroke_fill=(255, 255, 255),
        )
        y += text_height + spacing
