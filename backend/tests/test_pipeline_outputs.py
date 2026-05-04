from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image
import pytest

import manga_translator.pipeline as pipeline_module
from manga_translator.pipeline import PipelineOptions, PipelineServices, run_pipeline
from manga_translator.translation import VisionTranslationResult
from manga_translator.types import Box, BubbleRegion


def test_run_pipeline_writes_artifacts_and_returns_region_output():
    artifact_dir = Path(__file__).parents[1] / f".pipeline-test-artifacts-{uuid.uuid4().hex}"
    image_path = artifact_dir / "page.png"
    cleaned_path = artifact_dir / "page_cleaned.png"
    translated_path = artifact_dir / "page_translated.png"

    def fail_translate_fallback(text: str) -> str:
        raise AssertionError(f"fallback should not be called for {text!r}")

    services = PipelineServices(
        detect_bubbles=lambda path: [
            BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)
        ],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=lambda image, regions: {"t1": "やった"},
        translate_texts=lambda texts, series_name: {"t1": "I did it!"},
        translate_fallback=fail_translate_fallback,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        artifact_dir.mkdir(exist_ok=True)
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        Image.fromarray(image).save(image_path)

        results = run_pipeline(str(image_path), services=services)

        assert results == [
            {
                "bbox": (10, 10, 120, 80),
                "text": "やった",
                "translation": "I did it!",
                "confidence": 0.9,
                "bubble_id": "b1",
            }
        ]
        assert cleaned_path.exists()
        assert translated_path.exists()
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_run_pipeline_removes_cleaned_artifact_when_translated_write_fails(monkeypatch):
    artifact_dir = Path(__file__).parents[1] / f".pipeline-test-artifacts-{uuid.uuid4().hex}"
    image_path = artifact_dir / "page.png"
    cleaned_path = artifact_dir / "page_cleaned.png"

    def fail_translate_fallback(text: str) -> str:
        raise AssertionError(f"fallback should not be called for {text!r}")

    services = PipelineServices(
        detect_bubbles=lambda path: [
            BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)
        ],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=lambda image, regions: {"t1": "やった"},
        translate_texts=lambda texts, series_name: {"t1": "I did it!"},
        translate_fallback=fail_translate_fallback,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    write_calls: list[str] = []

    def fake_imwrite(path: str, image: np.ndarray) -> bool:
        write_calls.append(path)
        if path.endswith("_cleaned.png"):
            Path(path).write_bytes(b"cleaned")
            return True
        return False

    try:
        artifact_dir.mkdir(exist_ok=True)
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        Image.fromarray(image).save(image_path)
        monkeypatch.setattr(pipeline_module.cv2, "imwrite", fake_imwrite)

        with pytest.raises(OSError, match="Could not write translated image"):
            run_pipeline(str(image_path), services=services)

        assert write_calls == [str(cleaned_path), str(artifact_dir / "page_translated.png")]
        assert not cleaned_path.exists()
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_run_pipeline_writes_artifacts_to_output_dir_when_provided():
    artifact_dir = Path(__file__).parents[1] / f".pipeline-test-artifacts-{uuid.uuid4().hex}"
    output_dir = artifact_dir / "out"
    image_path = artifact_dir / "page.png"
    cleaned_path = output_dir / "page_cleaned.png"
    translated_path = output_dir / "page_translated.png"

    services = PipelineServices(
        detect_bubbles=lambda path: [
            BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)
        ],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=lambda image, regions: {"t1": "やった"},
        translate_texts=lambda texts, series_name: {"t1": "I did it!"},
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    try:
        artifact_dir.mkdir(exist_ok=True)
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        Image.fromarray(image).save(image_path)

        results = run_pipeline(
            str(image_path),
            options=PipelineOptions(output_dir=str(output_dir)),
            services=services,
        )

        assert cleaned_path.exists()
        assert translated_path.exists()
        assert not (artifact_dir / "page_cleaned.png").exists()
        assert not (artifact_dir / "page_translated.png").exists()
        assert results.image_path == str(image_path)
        assert results.cleaned_path == str(cleaned_path)
        assert results.translated_path == str(translated_path)
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_run_pipeline_save_cleaned_false_skips_cleaned_write_but_writes_translated(monkeypatch):
    artifact_dir = Path(__file__).parents[1] / f".pipeline-test-artifacts-{uuid.uuid4().hex}"
    image_path = artifact_dir / "page.png"
    cleaned_path = artifact_dir / "page_cleaned.png"
    translated_path = artifact_dir / "page_translated.png"

    services = PipelineServices(
        detect_bubbles=lambda path: [
            BubbleRegion(id="b1", box=Box(10, 10, 120, 80), confidence=0.9)
        ],
        translate_page_image=lambda image_path, regions, series_name: VisionTranslationResult(None, "test unavailable"),
        recognize_regions=lambda image, regions: {"t1": "やった"},
        translate_texts=lambda texts, series_name: {"t1": "I did it!"},
        translate_fallback=lambda text: text,
        make_text_mask=lambda image: np.zeros(image.shape[:2], dtype=np.uint8),
        inpaint=lambda image, text_mask, bubbles=None: image,
    )

    write_calls: list[str] = []

    def fake_imwrite(path: str, image: np.ndarray) -> bool:
        write_calls.append(path)
        if path.endswith("_cleaned.png"):
            raise AssertionError("cleaned image should not be written")
        Path(path).write_bytes(b"translated")
        return True

    try:
        artifact_dir.mkdir(exist_ok=True)
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        Image.fromarray(image).save(image_path)
        monkeypatch.setattr(pipeline_module.cv2, "imwrite", fake_imwrite)

        results = run_pipeline(
            str(image_path),
            options=PipelineOptions(save_cleaned=False),
            services=services,
        )

        assert write_calls == [str(translated_path)]
        assert not cleaned_path.exists()
        assert translated_path.exists()
        assert results.cleaned_path is None
        assert results.translated_path == str(translated_path)
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)
