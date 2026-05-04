import numpy as np
from pathlib import Path
from uuid import uuid4

import manga_translator.pipeline as pipeline_module
from manga_translator.pipeline import PipelineOptions, PipelineServices, run_document_pipeline
from manga_translator.translation import VisionTranslation, VisionTranslationResult
from manga_translator.types import Box, BubbleRegion, RenderedRegion


def test_run_document_pipeline_uses_services_in_order():
    image_path = Path(f"pipeline_contract_page_{uuid4().hex}.png")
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

    def fallback(text):
        raise AssertionError("Fallback translation should not be called")

    def mask(image):
        calls.append("mask")
        return np.zeros(image.shape[:2], dtype=np.uint8)

    def inpaint(image, text_mask, bubbles=None):
        calls.append("inpaint")
        return image

    services = PipelineServices(
        detect_bubbles=detect,
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=ocr,
        translate_texts=translate,
        translate_fallback=fallback,
        make_text_mask=mask,
        inpaint=inpaint,
    )

    try:
        result = run_document_pipeline(str(image_path), services=services)
    finally:
        image_path.unlink(missing_ok=True)

    assert calls == ["detect", "ocr", "translate", "mask", "inpaint"]
    assert result.document.text_regions[0].source_text == "こんにちは"
    assert result.document.text_regions[0].translated_text == "Hello"
    assert result.rendered_regions[0].overflow is False


def test_run_document_pipeline_complete_vision_translation_skips_ocr_and_text_translation():
    image_path = Path(f"pipeline_vision_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    calls = []

    def detect(path):
        calls.append("detect")
        return [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)]

    def translate_page_image(path, regions, series_name):
        calls.append(("vision", path, [region.id for region in regions], series_name))
        return VisionTranslationResult(
            {"t1": VisionTranslation(original="こんにちは", translation="Hello")},
            "ok",
        )

    def fail_stage(*args):
        raise AssertionError("OCR and text translation should be skipped after complete vision translation")

    def mask(image):
        calls.append("mask")
        return np.zeros(image.shape[:2], dtype=np.uint8)

    def inpaint(image, text_mask, bubbles=None):
        calls.append("inpaint")
        return image

    services = PipelineServices(
        detect_bubbles=detect,
        translate_page_image=translate_page_image,
        recognize_regions=fail_stage,
        translate_texts=fail_stage,
        translate_fallback=fail_stage,
        make_text_mask=mask,
        inpaint=inpaint,
    )

    try:
        result = run_document_pipeline(str(image_path), series_name="Test Series", services=services)
    finally:
        image_path.unlink(missing_ok=True)

    assert calls == [
        "detect",
        ("vision", str(image_path), ["t1"], "Test Series"),
        "mask",
        "inpaint",
    ]
    assert result.document.text_regions[0].source_text == "こんにちは"
    assert result.document.text_regions[0].translated_text == "Hello"


def test_run_document_pipeline_options_context_overrides_legacy_series_name_and_forwards_config():
    image_path = Path(f"pipeline_options_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    calls = []

    def translate_page_image(path, regions, series_name, config=None):
        calls.append(("vision", series_name, config))
        return VisionTranslationResult(None, "test unavailable")

    def translate_texts(texts, series_name, config=None):
        calls.append(("text", series_name, config))
        return {"t1": "Hola"}

    services = PipelineServices(
        detect_bubbles=lambda path: [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)],
        translate_page_image=translate_page_image,
        recognize_regions=lambda image, regions: {"t1": "こんにちは"},
        translate_texts=translate_texts,
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    options = PipelineOptions(
        context="Explicit context",
        target_language="Spanish",
        translator_model="test-model",
        api_key="test-key",
    )

    try:
        result = run_document_pipeline(
            str(image_path),
            series_name="Legacy Series",
            options=options,
            services=services,
        )
    finally:
        image_path.unlink(missing_ok=True)

    assert result.document.text_regions[0].translated_text == "Hola"
    assert calls[0][1] == "Explicit context"
    assert calls[1][1] == "Explicit context"
    for _, _, config in calls:
        assert config.context == "Explicit context"
        assert config.target_language == "Spanish"
        assert config.model == "test-model"
        assert config.api_key == "test-key"


def test_run_document_pipeline_uses_legacy_series_name_when_options_context_is_absent():
    image_path = Path(f"pipeline_legacy_context_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    seen_contexts = []

    services = PipelineServices(
        detect_bubbles=lambda path: [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)],
        translate_page_image=lambda image_path, regions, series_name, config=None: (
            seen_contexts.append((series_name, config.context)),
            VisionTranslationResult(None, "test unavailable"),
        )[1],
        recognize_regions=lambda image, regions: {"t1": "こんにちは"},
        translate_texts=lambda texts, series_name, config=None: (
            seen_contexts.append((series_name, config.context)),
            {"t1": "Hello"},
        )[1],
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        run_document_pipeline(
            str(image_path),
            series_name="Legacy Series",
            options=PipelineOptions(target_language="English"),
            services=services,
        )
    finally:
        image_path.unlink(missing_ok=True)

    assert seen_contexts == [("Legacy Series", "Legacy Series"), ("Legacy Series", "Legacy Series")]


def test_run_document_pipeline_passes_target_language_to_fallback_when_supported():
    image_path = Path(f"pipeline_fallback_language_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    fallback_calls = []

    services = PipelineServices(
        detect_bubbles=lambda path: [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=lambda image, regions: {"t1": "こんにちは"},
        translate_texts=lambda texts, series_name: None,
        translate_fallback=lambda text, target_lang="en": (
            fallback_calls.append((text, target_lang)),
            "Hola",
        )[1],
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        result = run_document_pipeline(
            str(image_path),
            options=PipelineOptions(target_language="Spanish"),
            services=services,
        )
    finally:
        image_path.unlink(missing_ok=True)

    assert fallback_calls == [("こんにちは", "Spanish")]
    assert result.document.text_regions[0].translated_text == "Hola"


def test_run_document_pipeline_passes_font_path_to_renderer(monkeypatch):
    image_path = Path(f"pipeline_font_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    font_paths = []

    def fake_render_regions(image, regions, font_path=None):
        font_paths.append(font_path)
        return image, [
            RenderedRegion(
                text_region_id=regions[0].id,
                bubble_id=regions[0].bubble_id,
                font_size=12,
                lines=[regions[0].translated_text],
                overflow=False,
                render_box=regions[0].box,
            )
        ]

    services = PipelineServices(
        detect_bubbles=lambda path: [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=lambda image, regions: {"t1": "こんにちは"},
        translate_texts=lambda texts, series_name: {"t1": "Hello"},
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        monkeypatch.setattr(pipeline_module, "render_regions", fake_render_regions)
        run_document_pipeline(
            str(image_path),
            options=PipelineOptions(font_path="fonts/manga.ttf"),
            services=services,
        )
    finally:
        image_path.unlink(missing_ok=True)

    assert font_paths == ["fonts/manga.ttf"]


def test_run_document_pipeline_partial_vision_translation_falls_back_to_ocr_path():
    image_path = Path(f"pipeline_vision_partial_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    calls = []

    def detect(path):
        calls.append("detect")
        return [
            BubbleRegion(id="b1", box=Box(10, 10, 70, 80), confidence=0.9),
            BubbleRegion(id="b2", box=Box(90, 10, 150, 80), confidence=0.8),
        ]

    def translate_page_image(path, regions, series_name):
        calls.append("vision")
        return VisionTranslationResult(
            {"t1": VisionTranslation(original="こんにちは", translation="Hello")},
            "partial test result",
        )

    def ocr(image, regions):
        calls.append("ocr")
        return {"t1": "こんにちは", "t2": "さようなら"}

    def translate(texts, series_name):
        calls.append("translate")
        return {"t1": "Hello", "t2": "Goodbye"}

    services = PipelineServices(
        detect_bubbles=detect,
        translate_page_image=translate_page_image,
        recognize_regions=ocr,
        translate_texts=translate,
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        result = run_document_pipeline(str(image_path), services=services)
    finally:
        image_path.unlink(missing_ok=True)

    assert calls == ["detect", "vision", "ocr", "translate"]
    source_by_id = {region.id: region.source_text for region in result.document.text_regions}
    translation_by_id = {region.id: region.translated_text for region in result.document.text_regions}
    assert source_by_id == {"t1": "こんにちは", "t2": "さようなら"}
    assert translation_by_id == {"t1": "Hello", "t2": "Goodbye"}


def test_run_document_pipeline_suppresses_duplicate_bubble_detections():
    image_path = Path(f"pipeline_duplicate_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    seen_region_counts = []

    def ocr(image, regions):
        seen_region_counts.append(len(regions))
        return {"t1": "こんにちは"}

    services = PipelineServices(
        detect_bubbles=lambda path: [
            BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.60),
            BubbleRegion(id="b2", box=Box(12, 12, 118, 78), confidence=0.95),
        ],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=ocr,
        translate_texts=lambda texts, series_name: {"t1": "Hello"},
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        result = run_document_pipeline(str(image_path), services=services)
    finally:
        image_path.unlink(missing_ok=True)

    assert seen_region_counts == [1]
    assert len(result.document.text_regions) == 1
    assert result.document.text_regions[0].confidence == 0.95


def test_run_document_pipeline_reports_progress():
    image_path = Path(f"pipeline_progress_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    progress = []

    services = PipelineServices(
        detect_bubbles=lambda path: [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=lambda image, regions: {"t1": "こんにちは"},
        translate_texts=lambda texts, series_name: {"t1": "Hello"},
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        run_document_pipeline(str(image_path), services=services, on_progress=progress.append)
    finally:
        image_path.unlink(missing_ok=True)

    assert progress == [
        "Loading image",
        "Detecting bubbles",
        "Detected 1 bubble(s)",
        "Translating page with vision LLM",
        "Vision translation unavailable or incomplete (test unavailable); falling back to OCR",
        "Running OCR for 1 region(s)",
        "Translating text",
        "Generating text mask",
        "Inpainting source text",
        "Rendering translated text",
        "Pipeline complete",
    ]


def test_run_document_pipeline_reports_vision_success_progress():
    image_path = Path(f"pipeline_vision_progress_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    progress = []

    services = PipelineServices(
        detect_bubbles=lambda path: [BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(
            {"t1": VisionTranslation(original="こんにちは", translation="Hello")},
            "ok",
        ),
        recognize_regions=lambda image, regions: (_ for _ in ()).throw(AssertionError("OCR should be skipped")),
        translate_texts=lambda texts, series_name: (_ for _ in ()).throw(AssertionError("text translation should be skipped")),
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        run_document_pipeline(str(image_path), services=services, on_progress=progress.append)
    finally:
        image_path.unlink(missing_ok=True)

    assert "Vision translation complete" in progress
    assert "Vision translation unavailable or incomplete (test unavailable); falling back to OCR" not in progress


def test_run_document_pipeline_skips_heavy_stages_when_no_bubbles():
    image_path = Path(f"pipeline_empty_page_{uuid4().hex}.png")
    import cv2

    cv2.imwrite(str(image_path), np.full((100, 160, 3), 255, dtype=np.uint8))
    calls = []

    def fail_stage(*args):
        raise AssertionError("Heavy stage should not be called when no bubbles are detected")

    services = PipelineServices(
        detect_bubbles=lambda path: [],
        translate_page_image=fail_stage,
        recognize_regions=fail_stage,
        translate_texts=fail_stage,
        translate_fallback=fail_stage,
        make_text_mask=fail_stage,
        inpaint=lambda image, text_mask, bubbles=None: fail_stage(),
    )

    try:
        result = run_document_pipeline(str(image_path), services=services)
    finally:
        image_path.unlink(missing_ok=True)

    assert calls == []
    assert result.document.text_regions == []
    assert result.document.bubbles == []
    assert result.rendered_regions == []
