from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def inset(self, x_ratio: float, y_ratio: float) -> "Box":
        dx = int(self.width * x_ratio)
        dy = int(self.height * y_ratio)
        return Box(self.x1 + dx, self.y1 + dy, self.x2 - dx, self.y2 - dy)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class BubbleRegion:
    id: str
    box: Box
    confidence: float
    text_region_ids: list[str] = field(default_factory=list)


@dataclass
class TextRegion:
    id: str
    box: Box
    confidence: float
    source_text: str = ""
    translated_text: str = ""
    bubble_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RenderedRegion:
    text_region_id: str
    bubble_id: str | None
    font_size: int
    lines: list[str]
    overflow: bool
    render_box: Box


@dataclass
class PageDocument:
    image_path: str
    width: int
    height: int
    text_regions: list[TextRegion] = field(default_factory=list)
    bubbles: list[BubbleRegion] = field(default_factory=list)
