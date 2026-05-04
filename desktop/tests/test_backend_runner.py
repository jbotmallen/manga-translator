from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from PIL import Image

from desktop.backend_runner import (
    AppSettings,
    ImageLimits,
    SanitizationResult,
    batch_count_choices,
    build_pipeline_options,
    collect_images,
    max_batch_count_for_os,
    sanitize_settings,
    validate_image_paths,
    run_batch,
)


def test_collect_images_accepts_files_and_sorted_folder_contents():
    artifact_dir = _artifact_dir()
    folder = artifact_dir / "pages"
    try:
        folder.mkdir(parents=True)
        (folder / "b.webp").write_bytes(b"image")
        (folder / "a.png").write_bytes(b"image")
        (folder / "notes.txt").write_text("ignore", encoding="utf-8")
        loose_image = artifact_dir / "cover.jpg"
        loose_image.write_bytes(b"image")

        assert collect_images([str(folder), str(loose_image), str(folder / "notes.txt")]) == [
            str(folder / "a.png"),
            str(folder / "b.webp"),
            str(loose_image),
        ]
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_validate_image_paths_rejects_oversized_too_many_and_long_paths():
    artifact_dir = _artifact_dir()
    artifact_dir.mkdir(parents=True)
    first = artifact_dir / "a.png"
    second = artifact_dir / "b.png"
    Image.new("RGB", (1, 1), "white").save(first)
    Image.new("RGB", (50, 50), "white").save(second)
    long_name = artifact_dir / ("x" * 80 + ".png")
    Image.new("RGB", (1, 1), "white").save(long_name)

    try:
        result = validate_image_paths(
            [str(first), str(second), str(long_name)],
            limits=ImageLimits(
                max_file_bytes=first.stat().st_size + 1,
                max_batch_count=1,
                max_path_chars=len(str(first)) + 5,
            ),
        )

        assert isinstance(result, SanitizationResult)
        assert result.accepted == [str(first)]
        assert any("File too large" in warning for warning in result.rejected[str(second)])
        assert any("Path too long" in warning for warning in result.rejected[str(long_name)])
        assert any("Batch limit reached" in warning for warning in result.rejected[str(second)])
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_validate_image_paths_rejects_images_above_pixel_limit():
    artifact_dir = _artifact_dir()
    artifact_dir.mkdir(parents=True)
    image_path = artifact_dir / "large.png"
    Image.new("RGB", (10, 10), "white").save(image_path)

    try:
        result = validate_image_paths(
            [str(image_path)],
            limits=ImageLimits(max_file_bytes=1024 * 1024, max_batch_count=1, max_pixels=50),
        )

        assert result.accepted == []
        assert any("Image dimensions too large" in warning for warning in result.rejected[str(image_path)])
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_sanitize_settings_trims_and_clamps_text_fields():
    settings = sanitize_settings(
        AppSettings(
            output_dir="  out  ",
            context="x" * 20,
            target_language="  English\n ",
            translator_model=" gemini\t ",
            api_key=" key\r\n ",
            font_path=" font.ttf ",
        ),
        max_context_chars=8,
        max_field_chars=10,
    )

    assert settings.output_dir == "out"
    assert settings.context == "x" * 8
    assert settings.target_language == "English"
    assert settings.translator_model == "gemini"
    assert settings.api_key == "key"
    assert settings.font_path == "font.ttf"


def test_batch_count_choices_do_not_exceed_os_limit():
    choices = batch_count_choices(os_limit=12)

    assert choices == [1, 2, 4, 8, 12]
    assert max(choices) <= 12
    assert max_batch_count_for_os(system="Windows", machine="AMD64", cpu_count=8) >= 8


def test_build_pipeline_options_trims_blank_optional_fields():
    options = build_pipeline_options(
        AppSettings(
            output_dir=" translated ",
            context=" chapter context ",
            target_language="Spanish",
            translator_model=" gemini-test ",
            api_key=" ",
            font_path=" fonts/test.ttf ",
            save_cleaned=False,
        )
    )

    assert options.output_dir == "translated"
    assert options.context == "chapter context"
    assert options.target_language == "Spanish"
    assert options.translator_model == "gemini-test"
    assert options.api_key is None
    assert options.font_path == "fonts/test.ttf"
    assert options.save_cleaned is False


def test_run_batch_continues_after_failure_and_reports_progress():
    artifact_dir = _artifact_dir()
    artifact_dir.mkdir(parents=True)
    image_a = artifact_dir / "a.webp"
    image_b = artifact_dir / "b.webp"
    image_a.write_bytes(b"image")
    image_b.write_bytes(b"image")
    progress_messages = []

    class FakePipelineOutput(list):
        translated_path = "out/a_translated.png"
        cleaned_path = "out/a_cleaned.png"

    def fake_pipeline(image_path, options=None, on_progress=None):
        on_progress("Detecting bubbles")
        if image_path.endswith("b.webp"):
            raise RuntimeError("API rate limit exceeded")
        return FakePipelineOutput([{"text": "こんにちは", "translation": "Hello"}])

    try:
        results = run_batch(
            [str(image_a), str(image_b)],
            AppSettings(output_dir=str(artifact_dir / "out")),
            progress=lambda image, message: progress_messages.append((Path(image).name, message)),
            pipeline=fake_pipeline,
        )

        assert [result.status for result in results] == ["Complete", "Failed"]
        assert results[0].output_path == "out/a_translated.png"
        assert results[0].cleaned_path == "out/a_cleaned.png"
        assert results[1].error == "API rate limit exceeded"
        assert progress_messages == [("a.webp", "Detecting bubbles"), ("b.webp", "Detecting bubbles")]
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_run_batch_cancellation_before_second_item_stops_processing_second_pipeline_call():
    artifact_dir = _artifact_dir()
    artifact_dir.mkdir(parents=True)
    image_a = artifact_dir / "a.webp"
    image_b = artifact_dir / "b.webp"
    image_a.write_bytes(b"image")
    image_b.write_bytes(b"image")
    pipeline_calls = []
    cancel_checks = []

    class FakePipelineOutput(list):
        translated_path = "out/a_translated.png"
        cleaned_path = None

    def fake_pipeline(image_path, options=None, on_progress=None):
        pipeline_calls.append(Path(image_path).name)
        return FakePipelineOutput()

    def should_cancel():
        cancel_checks.append(len(cancel_checks))
        return len(cancel_checks) > 1

    try:
        results = run_batch(
            [str(image_a), str(image_b)],
            AppSettings(output_dir=str(artifact_dir / "out")),
            pipeline=fake_pipeline,
            should_cancel=should_cancel,
        )

        assert pipeline_calls == ["a.webp"]
        assert [result.status for result in results] == ["Complete", "Cancelled"]
        assert results[1].image_path == str(image_b)
        assert results[1].stage == "Cancelled"
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def test_run_batch_uses_unique_output_dirs_for_duplicate_stems():
    artifact_dir = _artifact_dir()
    artifact_dir.mkdir(parents=True)
    first = artifact_dir / "page.jpg"
    second = artifact_dir / "page.png"
    first.write_bytes(b"image")
    second.write_bytes(b"image")
    seen_output_dirs = []

    class FakePipelineOutput(list):
        translated_path = ""
        cleaned_path = None

    def fake_pipeline(image_path, options=None, on_progress=None):
        seen_output_dirs.append(options.output_dir)
        return FakePipelineOutput()

    try:
        run_batch(
            [str(first), str(second)],
            AppSettings(output_dir=str(artifact_dir / "out")),
            pipeline=fake_pipeline,
        )

        assert seen_output_dirs == [
            str(artifact_dir / "out" / "page_jpg"),
            str(artifact_dir / "out" / "page_png"),
        ]
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)


def _artifact_dir() -> Path:
    return Path(__file__).parents[1] / ".test-artifacts" / uuid.uuid4().hex
