# Bubble-Aware Manga Translator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the current one-file manga translation prototype into a tested, bubble-aware pipeline that detects text/bubbles, OCRs ordered regions, translates with page context, cleans text with masks/inpainting, and renders fitted translated text back into speech bubbles.

**Architecture:** Keep the existing Python backend and model assets, but split `backend/manga_pipeline.py` into focused modules with stable dataclasses. Use `manga_pipeline.py` as a compatibility CLI wrapper while new code lives under `backend/manga_translator/`. Start with deterministic geometry/rendering tests, then wire model-dependent stages behind small adapters.

**Tech Stack:** Python 3.12, OpenCV, Pillow, Ultralytics YOLO, vendored `comic-text-detector`, ONNX Manga OCR, Gemini/Google fallback translation, Simple-LaMa/OpenCV inpainting, pytest.

---

## Research Decision

Use a Koharu-style architecture, not the current bubble-only YOLO crop flow:

- `ogkalu/comic-text-and-bubble-detector` or current local YOLO for region proposals.
- `comic-text-detector` for dense text masks, not rectangle erase.
- OCR crops sorted in manga reading order.
- Full-page LLM translation with stable region IDs.
- Renderer fits text into usable bubble geometry and marks overflow explicitly.

Do not try to implement automatic “move text to connected boxes” first. First ship safe overflow detection and deterministic fit behavior. Connected overflow routing comes after bubble graph confidence is measurable.

## Target File Structure

- Create `backend/manga_translator/__init__.py`: package marker and public exports.
- Create `backend/manga_translator/types.py`: dataclasses for `Box`, `TextRegion`, `BubbleRegion`, `PageDocument`, `RenderedRegion`.
- Create `backend/manga_translator/geometry.py`: IoU, containment, grouping, reading-order sorting, text-to-bubble association.
- Create `backend/manga_translator/layout.py`: text wrapping, binary-search font fitting, overflow reporting, centered line layout.
- Create `backend/manga_translator/rendering.py`: Pillow rendering for fitted layouts.
- Create `backend/manga_translator/detection.py`: adapters for YOLO bubble detection and CTD text-mask generation.
- Create `backend/manga_translator/ocr.py`: OCR model loading and crop recognition.
- Create `backend/manga_translator/translation.py`: Gemini/context translation and fallback translation.
- Create `backend/manga_translator/inpainting.py`: mask dilation and Simple-LaMa/OpenCV cleanup.
- Create `backend/manga_translator/pipeline.py`: orchestrates detect -> OCR -> translate -> inpaint -> render.
- Modify `backend/manga_pipeline.py`: keep CLI entrypoint, delegate to `manga_translator.pipeline.run_pipeline`.
- Modify `backend/requirements.txt`: add `pytest`; add `google-genai` if not already installed in environment.
- Create `backend/tests/test_geometry.py`: unit tests for geometry and grouping.
- Create `backend/tests/test_layout.py`: unit tests for wrapping, fitting, overflow.
- Create `backend/tests/test_translation.py`: unit tests for Gemini JSON parsing and fallback behavior with fakes.
- Create `backend/tests/test_pipeline_contract.py`: model-free orchestration test using fake stage adapters.
- Modify `README.md`: update backend commands, test command, and model-stage notes.

## Success Criteria

- Geometry and layout tests pass without model downloads.
- Pipeline contract test proves stage order and data shape using fakes.
- Existing CLI still works: `python backend/manga_pipeline.py backend/manga.webp`.
- Output includes structured JSON-like stage data internally: regions, OCR, translations, fit status.
- Rendering never silently overlaps text outside a bubble. It either fits or marks `overflow=True`.

---

### Task 1: Add Test Harness And Core Types

**Files:**
- Create: `backend/manga_translator/__init__.py`
- Create: `backend/manga_translator/types.py`
- Create: `backend/tests/test_types_import.py`
- Modify: `backend/requirements.txt`

- [ ] **Step 1: Add pytest dependency**

Modify `backend/requirements.txt` to include:

```txt
optimum[onnxruntime]
ultralytics
huggingface_hub
opencv-python-headless
fastapi
uvicorn
python-multipart
pillow
simple-lama-inpainting
deep-translator
google-genai
pytest
```

- [ ] **Step 2: Create package marker**

Create `backend/manga_translator/__init__.py`:

```python
"""Bubble-aware manga translation pipeline."""

from .types import Box, BubbleRegion, PageDocument, RenderedRegion, TextRegion

__all__ = [
    "Box",
    "BubbleRegion",
    "PageDocument",
    "RenderedRegion",
    "TextRegion",
]
```

- [ ] **Step 3: Create typed document model**

Create `backend/manga_translator/types.py`:

```python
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
```

- [ ] **Step 4: Add import smoke test**

Create `backend/tests/test_types_import.py`:

```python
from manga_translator import Box, PageDocument


def test_box_area_and_document_import():
    box = Box(10, 20, 30, 50)
    doc = PageDocument(image_path="page.png", width=100, height=200)

    assert box.width == 20
    assert box.height == 30
    assert box.area == 600
    assert doc.text_regions == []
```

- [ ] **Step 5: Run test to verify it passes**

Run from `backend`:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_types_import.py -q
```

Expected:

```text
1 passed
```

---

### Task 2: Implement Geometry, Grouping, And Manga Reading Order

**Files:**
- Create: `backend/manga_translator/geometry.py`
- Create: `backend/tests/test_geometry.py`

- [ ] **Step 1: Write geometry tests**

Create `backend/tests/test_geometry.py`:

```python
from manga_translator.geometry import (
    associate_text_with_bubbles,
    group_overlapping_boxes,
    intersection_area,
    manga_reading_order,
    overlap_over_smaller,
)
from manga_translator.types import Box, BubbleRegion, TextRegion


def test_overlap_over_smaller_uses_smaller_box_area():
    a = Box(0, 0, 100, 100)
    b = Box(50, 50, 100, 100)

    assert intersection_area(a, b) == 2500
    assert overlap_over_smaller(a, b) == 1.0


def test_group_overlapping_boxes_merges_transitive_overlaps():
    boxes = [
        Box(0, 0, 50, 50),
        Box(40, 0, 90, 50),
        Box(200, 0, 250, 50),
    ]

    groups = group_overlapping_boxes(boxes, overlap_threshold=0.15)

    assert groups == [[0, 1], [2]]


def test_manga_reading_order_sorts_top_to_bottom_then_right_to_left():
    regions = [
        TextRegion(id="left_top", box=Box(0, 0, 50, 50), confidence=1.0),
        TextRegion(id="right_top", box=Box(100, 0, 150, 50), confidence=1.0),
        TextRegion(id="bottom", box=Box(50, 100, 100, 150), confidence=1.0),
    ]

    ordered = manga_reading_order(regions)

    assert [r.id for r in ordered] == ["right_top", "left_top", "bottom"]


def test_associate_text_with_containing_bubble():
    text = [
        TextRegion(id="t1", box=Box(20, 20, 40, 60), confidence=0.9),
        TextRegion(id="t2", box=Box(220, 20, 240, 60), confidence=0.9),
    ]
    bubbles = [
        BubbleRegion(id="b1", box=Box(0, 0, 100, 100), confidence=0.9),
        BubbleRegion(id="b2", box=Box(200, 0, 300, 100), confidence=0.9),
    ]

    associated_text, associated_bubbles = associate_text_with_bubbles(text, bubbles)

    assert [t.bubble_id for t in associated_text] == ["b1", "b2"]
    assert associated_bubbles[0].text_region_ids == ["t1"]
    assert associated_bubbles[1].text_region_ids == ["t2"]
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_geometry.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'manga_translator.geometry'
```

- [ ] **Step 3: Implement geometry module**

Create `backend/manga_translator/geometry.py`:

```python
from __future__ import annotations

from .types import Box, BubbleRegion, TextRegion


def intersection_area(a: Box, b: Box) -> int:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    if x1 >= x2 or y1 >= y2:
        return 0
    return (x2 - x1) * (y2 - y1)


def overlap_over_smaller(a: Box, b: Box) -> float:
    smaller = min(a.area, b.area)
    if smaller <= 0:
        return 0.0
    return intersection_area(a, b) / smaller


def contains_center(container: Box, item: Box) -> bool:
    cx, cy = item.center
    return container.x1 <= cx <= container.x2 and container.y1 <= cy <= container.y2


def group_overlapping_boxes(boxes: list[Box], overlap_threshold: float = 0.15) -> list[list[int]]:
    visited = [False] * len(boxes)
    groups: list[list[int]] = []

    for start in range(len(boxes)):
        if visited[start]:
            continue
        group = [start]
        visited[start] = True
        changed = True
        while changed:
            changed = False
            for idx, box in enumerate(boxes):
                if visited[idx]:
                    continue
                if any(overlap_over_smaller(boxes[group_idx], box) > overlap_threshold for group_idx in group):
                    visited[idx] = True
                    group.append(idx)
                    changed = True
        groups.append(group)

    return groups


def manga_reading_order(regions: list[TextRegion], row_tolerance: int = 40) -> list[TextRegion]:
    def key(region: TextRegion) -> tuple[int, int]:
        row = region.box.y1 // row_tolerance
        return (row, -region.box.x1)

    return sorted(regions, key=key)


def associate_text_with_bubbles(
    text_regions: list[TextRegion],
    bubbles: list[BubbleRegion],
) -> tuple[list[TextRegion], list[BubbleRegion]]:
    bubble_copies = [
        BubbleRegion(id=b.id, box=b.box, confidence=b.confidence, text_region_ids=[])
        for b in bubbles
    ]
    bubble_by_id = {b.id: b for b in bubble_copies}
    associated_text: list[TextRegion] = []

    for text in text_regions:
        candidates = [
            bubble for bubble in bubble_copies
            if contains_center(bubble.box, text.box) or overlap_over_smaller(bubble.box, text.box) > 0.5
        ]
        chosen = max(candidates, key=lambda b: overlap_over_smaller(b.box, text.box), default=None)
        bubble_id = chosen.id if chosen else None
        associated = TextRegion(
            id=text.id,
            box=text.box,
            confidence=text.confidence,
            source_text=text.source_text,
            translated_text=text.translated_text,
            bubble_id=bubble_id,
            metadata=dict(text.metadata),
        )
        associated_text.append(associated)
        if bubble_id:
            bubble_by_id[bubble_id].text_region_ids.append(text.id)

    return associated_text, bubble_copies
```

- [ ] **Step 4: Run geometry tests**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_geometry.py -q
```

Expected:

```text
4 passed
```

---

### Task 3: Implement Deterministic Text Layout And Overflow Detection

**Files:**
- Create: `backend/manga_translator/layout.py`
- Create: `backend/tests/test_layout.py`

- [ ] **Step 1: Write layout tests**

Create `backend/tests/test_layout.py`:

```python
from PIL import Image, ImageDraw, ImageFont

from manga_translator.layout import fit_text_to_box, wrap_text
from manga_translator.types import Box


def _draw():
    return ImageDraw.Draw(Image.new("RGB", (400, 300), "white"))


def _font(size):
    return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)


def test_wrap_text_splits_long_sentence():
    draw = _draw()
    lines = wrap_text("This is a translated manga sentence", _font(18), 120, draw)

    assert len(lines) > 1
    assert all(draw.textlength(line, font=_font(18)) <= 120 for line in lines)


def test_fit_text_to_box_returns_largest_fitting_font():
    draw = _draw()
    result = fit_text_to_box(
        text="I made it in time!",
        box=Box(0, 0, 180, 90),
        draw=draw,
        font_path="C:/Windows/Fonts/arial.ttf",
        min_size=10,
        max_size=42,
    )

    assert result.overflow is False
    assert 10 <= result.font_size <= 42
    assert result.lines


def test_fit_text_to_box_marks_overflow_at_min_font():
    draw = _draw()
    result = fit_text_to_box(
        text="supercalifragilisticexpialidocious " * 12,
        box=Box(0, 0, 80, 30),
        draw=draw,
        font_path="C:/Windows/Fonts/arial.ttf",
        min_size=18,
        max_size=18,
    )

    assert result.overflow is True
    assert result.font_size == 18
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_layout.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'manga_translator.layout'
```

- [ ] **Step 3: Implement layout module**

Create `backend/manga_translator/layout.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from PIL import ImageDraw, ImageFont

from .types import Box


@dataclass(frozen=True)
class FitResult:
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    font_size: int
    lines: list[str]
    overflow: bool
    content_box: Box


def load_font(size: int, font_path: str | None = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = [font_path, "fonts/CCWildWords Roman.ttf", "C:/Windows/Fonts/arial.ttf"]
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
                lines.append(chunk + "-")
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
```

- [ ] **Step 4: Run layout tests**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_layout.py -q
```

Expected:

```text
3 passed
```

---

### Task 4: Implement Renderer Around Layout Contract

**Files:**
- Create: `backend/manga_translator/rendering.py`
- Create: `backend/tests/test_rendering.py`

- [ ] **Step 1: Write rendering test**

Create `backend/tests/test_rendering.py`:

```python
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
    assert len(metadata) == 1
    assert isinstance(metadata[0], RenderedRegion)
    assert metadata[0].text_region_id == "t1"
    assert metadata[0].overflow is False
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_rendering.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'manga_translator.rendering'
```

- [ ] **Step 3: Implement rendering module**

Create `backend/manga_translator/rendering.py`:

```python
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .layout import block_height, fit_text_to_box, line_height
from .types import Box, RenderedRegion, TextRegion


def render_regions(
    image_bgr: np.ndarray,
    regions: list[TextRegion],
    font_path: str | None = None,
) -> tuple[np.ndarray, list[RenderedRegion]]:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_image)
    metadata: list[RenderedRegion] = []

    for region in regions:
        text = region.translated_text.strip()
        if not text:
            continue

        content_box = region.box.inset(0.12, 0.12)
        fit = fit_text_to_box(text, content_box, draw, font_path=font_path)
        _draw_centered(draw, fit.lines, fit.font, fit.font_size, fit.content_box)
        metadata.append(
            RenderedRegion(
                text_region_id=region.id,
                bubble_id=region.bubble_id,
                font_size=fit.font_size,
                lines=fit.lines,
                overflow=fit.overflow,
                render_box=fit.content_box,
            )
        )

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR), metadata


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font,
    font_size: int,
    box: Box,
) -> None:
    height = line_height(font)
    spacing = max(2, int(height * 0.25))
    total_height = block_height(lines, font)
    y = box.y1 + (box.height - total_height) // 2
    stroke_width = max(1, font_size // 14)

    for index, line in enumerate(lines):
        line_width = draw.textlength(line, font=font)
        x = int(box.x1 + (box.width - line_width) / 2)
        draw.text(
            (x, int(y + index * (height + spacing))),
            line,
            font=font,
            fill=(0, 0, 0),
            stroke_width=stroke_width,
            stroke_fill=(255, 255, 255),
        )
```

- [ ] **Step 4: Run rendering tests**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_rendering.py -q
```

Expected:

```text
1 passed
```

---

### Task 5: Move Model-Dependent Stages Behind Adapters

**Files:**
- Create: `backend/manga_translator/detection.py`
- Create: `backend/manga_translator/ocr.py`
- Create: `backend/manga_translator/inpainting.py`
- Create: `backend/manga_translator/translation.py`
- Create: `backend/tests/test_translation.py`

- [ ] **Step 1: Create detection adapter**

Create `backend/manga_translator/detection.py`:

```python
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .types import Box, BubbleRegion

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_REPO = "ogkalu/comic-speech-bubble-detector-yolov8m"
MODEL_FILENAME = "comic-speech-bubble-detector.pt"
MODEL_DIR = BACKEND_DIR / "models"
CTD_DIR = BACKEND_DIR / "lib" / "comic-text-detector"
CTD_MODEL_PATH = CTD_DIR / "data" / "comictextdetector.pt"


def get_bubble_model_path() -> str:
    local_path = MODEL_DIR / MODEL_FILENAME
    if local_path.exists():
        return str(local_path)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME, local_dir=str(MODEL_DIR))
    return str(local_path)


def detect_bubbles(image_path: str, conf: float = 0.25) -> list[BubbleRegion]:
    from ultralytics import YOLO

    model = YOLO(get_bubble_model_path())
    results = model.predict(image_path, imgsz=1024, conf=conf, verbose=False)
    bubbles: list[BubbleRegion] = []
    if not results:
        return bubbles

    for index, box in enumerate(results[0].boxes):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        bubbles.append(
            BubbleRegion(
                id=f"b{index + 1}",
                box=Box(int(x1), int(y1), int(x2), int(y2)),
                confidence=float(box.conf[0]),
            )
        )
    return bubbles


def generate_text_mask(image_bgr: np.ndarray, dilate_size: int = 7) -> np.ndarray:
    if str(CTD_DIR) not in sys.path:
        sys.path.insert(0, str(CTD_DIR))
    from inference import TextDetector
    from utils.textmask import REFINEMASK_INPAINT

    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
    except ImportError:
        pass

    detector = TextDetector(model_path=str(CTD_MODEL_PATH), input_size=1024, device=device, act="leaky")
    _, mask_refined, _ = detector(
        image_bgr,
        refine_mode=REFINEMASK_INPAINT,
        keep_undetected_mask=True,
    )
    kernel = np.ones((dilate_size, dilate_size), np.uint8)
    return cv2.dilate(mask_refined, kernel, iterations=2)
```

- [ ] **Step 2: Create OCR adapter**

Create `backend/manga_translator/ocr.py`:

```python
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
        max(0, box.y1 - padding):min(height, box.y2 + padding),
        max(0, box.x1 - padding):min(width, box.x2 + padding),
    ]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def recognize_crop(processor, model, crop: Image.Image) -> str:
    pixel_values = processor(images=crop, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].replace(" ", "")
```

- [ ] **Step 3: Create inpainting adapter**

Create `backend/manga_translator/inpainting.py`:

```python
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def inpaint_text(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    try:
        from simple_lama_inpainting import SimpleLama

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = SimpleLama()(Image.fromarray(image_rgb), Image.fromarray(mask))
        return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
    except ImportError:
        return cv2.inpaint(image_bgr, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
```

- [ ] **Step 4: Write translation parser tests**

Create `backend/tests/test_translation.py`:

```python
from manga_translator.translation import parse_json_object


def test_parse_json_object_accepts_plain_json():
    assert parse_json_object('{"1":"Hello"}') == {"1": "Hello"}


def test_parse_json_object_accepts_fenced_json():
    text = "```json\n{\"1\":\"Hello\"}\n```"
    assert parse_json_object(text) == {"1": "Hello"}
```

- [ ] **Step 5: Create translation adapter**

Create `backend/manga_translator/translation.py`:

```python
from __future__ import annotations

import json
import os
from pathlib import Path

SYSTEM_PROMPT = """You are an expert manga translator specializing in Japanese to English.

Rules:
- Translate each line naturally as spoken dialogue, not literal word-for-word
- Keep tone and personality
- Keep translations concise to fit speech bubbles
- Do NOT add quotation marks around translations
- Preserve character names and terminology
- Respond only with a JSON object mapping the same IDs to English translations
"""


def parse_json_object(text: str) -> dict[str, str]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1]
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    return json.loads(cleaned)


def load_gemini_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if api_key:
        return api_key

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return ""

    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def translate_with_gemini(texts: dict[str, str], series_name: str | None = None) -> dict[str, str] | None:
    api_key = load_gemini_key()
    if not api_key:
        return None

    from google import genai
    from google.genai import types

    system = SYSTEM_PROMPT
    if series_name:
        system += f"\nSeries context: {series_name}"

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        config=types.GenerateContentConfig(system_instruction=system, temperature=0.3),
        contents=json.dumps(texts, ensure_ascii=False),
    )
    return parse_json_object(response.text)


def translate_fallback(text: str, target_lang: str = "en") -> str:
    if not text.strip():
        return ""
    from deep_translator import GoogleTranslator

    return GoogleTranslator(source="ja", target=target_lang).translate(text)
```

- [ ] **Step 6: Run adapter tests**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_translation.py -q
```

Expected:

```text
2 passed
```

---

### Task 6: Build Orchestrator With Fakeable Stage Contract

**Files:**
- Create: `backend/manga_translator/pipeline.py`
- Create: `backend/tests/test_pipeline_contract.py`

- [ ] **Step 1: Write model-free pipeline contract test**

Create `backend/tests/test_pipeline_contract.py`:

```python
import numpy as np

from manga_translator.pipeline import PipelineServices, run_document_pipeline
from manga_translator.types import Box, BubbleRegion


def test_run_document_pipeline_uses_services_in_order(tmp_path):
    image_path = tmp_path / "page.png"
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))

    calls = []

    def detect(path):
        calls.append("detect")
        return [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)]

    def ocr(image, regions):
        calls.append("ocr")
        return {"t1": "こんにちは"}

    def translate(texts, series_name):
        calls.append("translate")
        return {"t1": "Hello"}

    def mask(image):
        calls.append("mask")
        return np.zeros(image.shape[:2], dtype=np.uint8)

    def inpaint(image, text_mask):
        calls.append("inpaint")
        return image

    services = PipelineServices(
        detect_bubbles=detect,
        recognize_regions=ocr,
        translate_texts=translate,
        make_text_mask=mask,
        inpaint=inpaint,
    )

    result = run_document_pipeline(str(image_path), services=services)

    assert calls == ["detect", "ocr", "translate", "mask", "inpaint"]
    assert result.document.text_regions[0].source_text == "こんにちは"
    assert result.document.text_regions[0].translated_text == "Hello"
    assert result.rendered_regions[0].overflow is False
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_pipeline_contract.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'manga_translator.pipeline'
```

- [ ] **Step 3: Implement pipeline orchestrator**

Create `backend/manga_translator/pipeline.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .detection import detect_bubbles as real_detect_bubbles
from .detection import generate_text_mask
from .geometry import associate_text_with_bubbles, manga_reading_order
from .inpainting import inpaint_text
from .ocr import crop_box, load_ocr_model, recognize_crop
from .rendering import render_regions
from .translation import translate_fallback, translate_with_gemini
from .types import Box, BubbleRegion, PageDocument, RenderedRegion, TextRegion


@dataclass
class PipelineServices:
    detect_bubbles: Callable[[str], list[BubbleRegion]]
    recognize_regions: Callable[[np.ndarray, list[TextRegion]], dict[str, str]]
    translate_texts: Callable[[dict[str, str], str | None], dict[str, str] | None]
    make_text_mask: Callable[[np.ndarray], np.ndarray]
    inpaint: Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class PipelineResult:
    document: PageDocument
    cleaned_image: np.ndarray
    translated_image: np.ndarray
    rendered_regions: list[RenderedRegion]


def default_services() -> PipelineServices:
    return PipelineServices(
        detect_bubbles=real_detect_bubbles,
        recognize_regions=recognize_regions_with_ocr,
        translate_texts=translate_with_gemini,
        make_text_mask=generate_text_mask,
        inpaint=inpaint_text,
    )


def recognize_regions_with_ocr(image_bgr: np.ndarray, regions: list[TextRegion]) -> dict[str, str]:
    processor, model = load_ocr_model()
    output: dict[str, str] = {}
    for region in regions:
        output[region.id] = recognize_crop(processor, model, crop_box(image_bgr, region.box))
    return output


def run_document_pipeline(
    image_path: str,
    series_name: str | None = None,
    services: PipelineServices | None = None,
) -> PipelineResult:
    active_services = services or default_services()
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    height, width = image.shape[:2]
    bubbles = active_services.detect_bubbles(image_path)
    text_regions = [
        TextRegion(id=f"t{index + 1}", box=bubble.box, confidence=bubble.confidence)
        for index, bubble in enumerate(bubbles)
    ]
    text_regions = manga_reading_order(text_regions)
    text_regions, bubbles = associate_text_with_bubbles(text_regions, bubbles)

    ocr_texts = active_services.recognize_regions(image, text_regions)
    for region in text_regions:
        region.source_text = ocr_texts.get(region.id, "")

    translations = active_services.translate_texts(
        {region.id: region.source_text for region in text_regions},
        series_name,
    )
    for region in text_regions:
        if translations and region.id in translations:
            region.translated_text = translations[region.id]
        else:
            region.translated_text = translate_fallback(region.source_text)

    mask = active_services.make_text_mask(image)
    cleaned = active_services.inpaint(image, mask)
    translated, rendered = render_regions(cleaned, text_regions)

    document = PageDocument(
        image_path=image_path,
        width=width,
        height=height,
        text_regions=text_regions,
        bubbles=bubbles,
    )
    return PipelineResult(
        document=document,
        cleaned_image=cleaned,
        translated_image=translated,
        rendered_regions=rendered,
    )


def run_pipeline(image_path: str, series_name: str | None = None) -> list[dict[str, object]]:
    result = run_document_pipeline(image_path, series_name=series_name)
    base = str(Path(image_path).with_suffix(""))
    cleaned_path = f"{base}_cleaned.png"
    translated_path = f"{base}_translated.png"
    cv2.imwrite(cleaned_path, result.cleaned_image)
    cv2.imwrite(translated_path, result.translated_image)
    return [
        {
            "bbox": region.box.as_tuple(),
            "text": region.source_text,
            "translation": region.translated_text,
            "confidence": region.confidence,
            "bubble_id": region.bubble_id,
        }
        for region in result.document.text_regions
    ]
```

- [ ] **Step 4: Run pipeline contract test**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_pipeline_contract.py -q
```

Expected:

```text
1 passed
```

---

### Task 7: Replace Legacy CLI With Thin Compatibility Wrapper

**Files:**
- Modify: `backend/manga_pipeline.py`
- Create: `backend/tests/test_cli_wrapper.py`

- [ ] **Step 1: Write wrapper import test**

Create `backend/tests/test_cli_wrapper.py`:

```python
import manga_pipeline


def test_legacy_module_exports_run_pipeline():
    assert callable(manga_pipeline.run_pipeline)
```

- [ ] **Step 2: Replace `backend/manga_pipeline.py` with wrapper**

Replace file content with:

```python
from __future__ import annotations

import argparse
import io
import os
import sys

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from manga_translator.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Manga Translation Pipeline")
    parser.add_argument("image", nargs="?", default="manga.webp", help="Path to manga image")
    parser.add_argument("--series", "-s", default=None, help="Series name for translation context")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: '{args.image}' not found.")
        return

    results = run_pipeline(args.image, series_name=args.series)
    for index, result in enumerate(results, start=1):
        print(f"[{index}] JA: {result['text']}")
        print(f"    EN: {result['translation']}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run wrapper test**

Run from `backend`:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_cli_wrapper.py -q
```

Expected:

```text
1 passed
```

- [ ] **Step 4: Run all model-free tests**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests -q
```

Expected:

```text
12 passed
```

---

### Task 8: Add Debug Artifacts And Fit Status Output

**Files:**
- Modify: `backend/manga_translator/pipeline.py`
- Create: `backend/tests/test_pipeline_outputs.py`

- [ ] **Step 1: Write output artifact test with fakes**

Create `backend/tests/test_pipeline_outputs.py`:

```python
import numpy as np

from manga_translator.pipeline import PipelineServices, run_pipeline
from manga_translator.types import Box, BubbleRegion


def test_run_pipeline_returns_bbox_text_translation_and_bubble_id(tmp_path, monkeypatch):
    image_path = tmp_path / "page.png"
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))

    services = PipelineServices(
        detect_bubbles=lambda path: [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)],
        recognize_regions=lambda image, regions: {"t1": "やった"},
        translate_texts=lambda texts, series_name: {"t1": "I did it!"},
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask: image,
    )

    import manga_translator.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "default_services", lambda: services)

    results = run_pipeline(str(image_path))

    assert results == [
        {
            "bbox": (10, 10, 120, 80),
            "text": "やった",
            "translation": "I did it!",
            "confidence": 0.9,
            "bubble_id": "b1",
        }
    ]
    assert (tmp_path / "page_cleaned.png").exists()
    assert (tmp_path / "page_translated.png").exists()
```

- [ ] **Step 2: Run output test**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_pipeline_outputs.py -q
```

Expected:

```text
1 passed
```

- [ ] **Step 3: If test fails because `run_pipeline` cannot be monkeypatched**

Change `run_pipeline` signature in `backend/manga_translator/pipeline.py`:

```python
def run_pipeline(
    image_path: str,
    series_name: str | None = None,
    services: PipelineServices | None = None,
) -> list[dict[str, object]]:
    result = run_document_pipeline(image_path, series_name=series_name, services=services)
```

Then update wrapper call to still pass only image and series.

- [ ] **Step 4: Run full tests**

Run:

```powershell
.\venv\Scripts\python.exe -m pytest tests -q
```

Expected:

```text
13 passed
```

---

### Task 9: Update README With Real Commands And Known Limitations

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace outdated README backend section**

Update `README.md` backend instructions to:

```markdown
## Backend

The backend is a local Python manga translation pipeline:

1. Detect speech bubbles/text regions.
2. OCR detected regions.
3. Translate all detected text with page context.
4. Generate a dense text mask.
5. Inpaint removed source text.
6. Render translated text back into fitted bubble boxes.

### Setup

```powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### Run Tests

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest tests -q
```

### Run Pipeline

```powershell
cd backend
.\venv\Scripts\python.exe manga_pipeline.py manga.webp --series "optional series name"
```

The first OCR/model run may download model files. Set `GEMINI_API_KEY` in `backend/.env` to enable Gemini translation; otherwise fallback translation is used.

### Current Limitations

- Bubble detection uses bounding boxes, not exact balloon polygons.
- Text fitting shrinks and wraps first; overflow is marked instead of silently drawing outside the bubble.
- Automatic routing into connected bubbles is intentionally deferred until bubble-connection detection is measurable.
```

- [ ] **Step 2: Run README command smoke test**

Run:

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest tests -q
```

Expected:

```text
13 passed
```

---

### Task 10: Manual Model Pipeline Verification

**Files:**
- No code edits expected.

- [ ] **Step 1: Run full pipeline on sample**

Run from `backend`:

```powershell
.\venv\Scripts\python.exe manga_pipeline.py manga.webp
```

Expected:

```text
[1] JA: ...
    EN: ...
```

Expected files:

```text
backend/manga_cleaned.png
backend/manga_translated.png
```

- [ ] **Step 2: Inspect generated artifacts**

Open output images manually and verify:

- Source text is removed or at least not overlaid with original text.
- Translation appears inside detected box.
- Font size is readable.
- No translated line extends outside its render box.

- [ ] **Step 3: Record known model failures**

If OCR or detection fails, add a short note to `README.md` under `Current Limitations` with the exact failure:

```markdown
- On `backend/manga.webp`, current detector misses [describe region] at default confidence `0.25`.
```

- [ ] **Step 4: Final verification**

Run:

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest tests -q
.\venv\Scripts\python.exe manga_pipeline.py manga.webp
```

Expected:

```text
13 passed
```

and translated image written.

---

## Future Work After This Plan

- Replace bubble-only detection with `ogkalu/comic-text-and-bubble-detector` when integration is stable.
- Add polygon or mask-based bubble interiors for better oval fitting.
- Add connected-bubble graph routing only after tests can prove bubble adjacency/tail confidence.
- Add editable PSD/export layer format if scanlation workflow matters.
- Add FastAPI endpoints after backend pipeline contract stabilizes.

## Self-Review

- Spec coverage: Plan covers open-source architecture selection, text/bubble detection, grouped OCR, contextual translation, mask/inpaint cleanup, relative font fitting, placement, and overflow handling.
- Placeholder scan: No `TBD`, `TODO`, or unspecified test steps remain.
- Type consistency: `Box`, `TextRegion`, `BubbleRegion`, `PageDocument`, `RenderedRegion`, `PipelineServices`, and `PipelineResult` names are consistent across tasks.
