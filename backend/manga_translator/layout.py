from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import ImageDraw, ImageFont

from .types import Box

REPO_FONT_PATH = Path(__file__).resolve().parents[1] / "fonts" / "CCWildWords Roman.ttf"


@dataclass(frozen=True)
class FitResult:
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    font_size: int
    lines: list[str]
    overflow: bool
    content_box: Box


def load_font(size: int, font_path: str | None = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = [font_path, str(REPO_FONT_PATH), "C:/Windows/Fonts/arial.ttf"]
    for path in [p for p in paths if p]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrap_text(text: str, font: ImageFont.ImageFont, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)

        if draw.textlength(word, font=font) <= max_width:
            current = word
            continue

        chunk = ""
        for char in word:
            candidate_chunk = chunk + char
            if chunk and draw.textlength(candidate_chunk + "-", font=font) > max_width:
                hyphenated = chunk + "-"
                if draw.textlength(hyphenated, font=font) <= max_width:
                    lines.append(hyphenated)
                else:
                    lines.append(chunk)
                chunk = char
            else:
                chunk = candidate_chunk
        current = chunk

    if current:
        lines.append(current)
    return lines


def line_height(font: ImageFont.ImageFont) -> int:
    bbox = font.getbbox("Ay")
    return max(1, bbox[3] - bbox[1])


def block_height(lines: list[str], font: ImageFont.ImageFont) -> int:
    if not lines:
        return 0
    height = line_height(font)
    spacing = max(2, int(height * 0.25))
    return len(lines) * height + (len(lines) - 1) * spacing


def lines_fit(lines: list[str], font: ImageFont.ImageFont, box: Box, draw: ImageDraw.ImageDraw) -> bool:
    if block_height(lines, font) > box.height:
        return False
    return all(draw.textlength(line, font=font) <= box.width for line in lines)


def fit_text_to_box(
    text: str,
    box: Box,
    draw: ImageDraw.ImageDraw,
    font_path: str | None = None,
    min_size: int = 10,
    max_size: int = 60,
) -> FitResult:
    best_font = load_font(min_size, font_path)
    best_lines = wrap_text(text, best_font, box.width, draw)
    best_size = min_size
    overflow = not lines_fit(best_lines, best_font, box, draw)

    lo = min_size
    hi = max_size
    while lo <= hi:
        mid = (lo + hi) // 2
        font = load_font(mid, font_path)
        lines = wrap_text(text, font, box.width, draw)
        if lines_fit(lines, font, box, draw):
            best_font = font
            best_lines = lines
            best_size = mid
            overflow = False
            lo = mid + 1
        else:
            hi = mid - 1

    return FitResult(
        font=best_font,
        font_size=best_size,
        lines=best_lines,
        overflow=overflow,
        content_box=box,
    )
