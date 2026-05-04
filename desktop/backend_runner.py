from __future__ import annotations

import sys
from dataclasses import dataclass, replace
import os
import platform
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from manga_translator.pipeline import PipelineOptions, run_pipeline

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_PATH_CHARS = 240
DEFAULT_MAX_PIXELS = 20_000_000
DEFAULT_MAX_CONTEXT_CHARS = 4000
DEFAULT_MAX_FIELD_CHARS = 512

ProgressCallback = Callable[[str, str], None]
CancelCallback = Callable[[], bool]


@dataclass(frozen=True)
class AppSettings:
    output_dir: str
    context: str = ""
    target_language: str = "English"
    translator_model: str = "gemini-3.1-pro-preview"
    api_key: str = ""
    font_path: str = ""
    save_cleaned: bool = True
    max_batch_count: int = 24


@dataclass(frozen=True)
class ImageLimits:
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_batch_count: int = 24
    max_path_chars: int = DEFAULT_MAX_PATH_CHARS
    max_pixels: int = DEFAULT_MAX_PIXELS


@dataclass(frozen=True)
class SanitizationResult:
    accepted: list[str]
    rejected: dict[str, list[str]]


@dataclass(frozen=True)
class QueueItem:
    image_path: str
    status: str = "Queued"
    stage: str = "Waiting"
    output_path: str = ""
    error: str = ""


@dataclass(frozen=True)
class JobResult:
    image_path: str
    status: str
    stage: str
    output_path: str = ""
    cleaned_path: str | None = None
    error: str = ""
    results: list[dict[str, object]] | None = None


def collect_images(paths: list[str]) -> list[str]:
    images: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            images.extend(
                child
                for child in sorted(path.iterdir(), key=lambda item: item.name.lower())
                if _is_supported_image(child)
            )
        elif _is_supported_image(path):
            images.append(path)
    return [str(path) for path in _dedupe_preserve_order(images)]


def build_pipeline_options(settings: AppSettings) -> PipelineOptions:
    settings = sanitize_settings(settings)
    return PipelineOptions(
        context=_optional_text(settings.context),
        target_language=settings.target_language or "English",
        translator_model=_optional_text(settings.translator_model),
        api_key=_optional_text(settings.api_key),
        font_path=_optional_text(settings.font_path),
        output_dir=_optional_text(settings.output_dir),
        save_cleaned=settings.save_cleaned,
    )


def sanitize_settings(
    settings: AppSettings,
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
) -> AppSettings:
    return AppSettings(
        output_dir=_clean_text(settings.output_dir, max_field_chars),
        context=_clean_text(settings.context, max_context_chars),
        target_language=_clean_text(settings.target_language, max_field_chars) or "English",
        translator_model=_clean_text(settings.translator_model, max_field_chars),
        api_key=_clean_text(settings.api_key, max_field_chars),
        font_path=_clean_text(settings.font_path, max_field_chars),
        save_cleaned=settings.save_cleaned,
        max_batch_count=max(1, settings.max_batch_count),
    )


def validate_image_paths(
    image_paths: list[str],
    *,
    limits: ImageLimits | None = None,
) -> SanitizationResult:
    active_limits = limits or ImageLimits(max_batch_count=max_batch_count_for_os())
    accepted: list[str] = []
    rejected: dict[str, list[str]] = {}

    for image_path in image_paths:
        path = Path(image_path)
        problems: list[str] = []
        if len(str(path)) > active_limits.max_path_chars:
            problems.append(f"Path too long ({len(str(path))}/{active_limits.max_path_chars})")
        if not _is_supported_image(path):
            problems.append("Unsupported or missing image")
        else:
            try:
                size = path.stat().st_size
            except OSError as exc:
                problems.append(f"Cannot read file size: {exc}")
            else:
                if size > active_limits.max_file_bytes:
                    problems.append(
                        f"File too large ({_format_bytes(size)} > {_format_bytes(active_limits.max_file_bytes)})"
                    )
            pixel_count = _image_pixel_count(path)
            if pixel_count is None:
                problems.append("Cannot read image dimensions")
            elif pixel_count > active_limits.max_pixels:
                problems.append(
                    f"Image dimensions too large ({pixel_count:,} px > {active_limits.max_pixels:,} px)"
                )
        if len(accepted) >= active_limits.max_batch_count:
            problems.append(f"Batch limit reached ({active_limits.max_batch_count})")

        if problems:
            rejected[str(path)] = problems
        else:
            accepted.append(str(path))
    return SanitizationResult(accepted=accepted, rejected=rejected)


def max_batch_count_for_os(
    *,
    system: str | None = None,
    machine: str | None = None,
    cpu_count: int | None = None,
) -> int:
    active_system = (system or platform.system()).lower()
    active_machine = (machine or platform.machine()).lower()
    active_cpu_count = cpu_count if cpu_count is not None else (os.cpu_count() or 2)
    is_64_bit = "64" in active_machine or sys.maxsize > 2**32

    if not is_64_bit:
        return 6
    if active_system == "windows":
        return 24 if active_cpu_count >= 8 else 16
    if active_system == "darwin":
        return 20 if active_cpu_count >= 8 else 12
    return 32 if active_cpu_count >= 8 else 16


def batch_count_choices(os_limit: int | None = None) -> list[int]:
    limit = os_limit or max_batch_count_for_os()
    base = [1, 2, 4, 8, 12, 16, 24, 32]
    choices = [value for value in base if value <= limit]
    if limit not in choices:
        choices.append(limit)
    return choices


def run_batch(
    image_paths: list[str],
    settings: AppSettings,
    *,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
    pipeline: Callable[..., object] = run_pipeline,
) -> list[JobResult]:
    duplicate_stems = _duplicate_stems(image_paths)
    base_options = build_pipeline_options(settings)
    results: list[JobResult] = []

    for image_path in image_paths:
        if should_cancel is not None and should_cancel():
            results.append(
                JobResult(
                    image_path=image_path,
                    status="Cancelled",
                    stage="Cancelled",
                )
            )
            break

        options = _options_for_image(base_options, image_path, duplicate_stems)

        def on_progress(message: str, current_image: str = image_path) -> None:
            if progress is not None:
                progress(current_image, message)

        try:
            pipeline_output = pipeline(image_path, options=options, on_progress=on_progress)
            results.append(
                JobResult(
                    image_path=image_path,
                    status="Complete",
                    stage="Complete",
                    output_path=str(getattr(pipeline_output, "translated_path", "")),
                    cleaned_path=getattr(pipeline_output, "cleaned_path", None),
                    results=list(pipeline_output),
                )
            )
        except Exception as exc:
            results.append(
                JobResult(
                    image_path=image_path,
                    status="Failed",
                    stage="Error",
                    error=str(exc),
                )
            )
    return results


def _is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _dedupe_preserve_order(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    output: list[Path] = []
    for path in paths:
        key = str(path.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(path)
    return output


def _optional_text(value: str) -> str | None:
    cleaned = value.strip()
    return cleaned or None


def _clean_text(value: str, max_chars: int) -> str:
    cleaned = "".join(char for char in value.strip() if char >= " " and char != "\x7f")
    return cleaned[:max_chars]


def _format_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def _image_pixel_count(path: Path) -> int | None:
    try:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
            return width * height
    except Exception:
        return None


def _duplicate_stems(image_paths: list[str]) -> set[str]:
    counts: dict[str, int] = {}
    for image_path in image_paths:
        stem = Path(image_path).stem.lower()
        counts[stem] = counts.get(stem, 0) + 1
    return {stem for stem, count in counts.items() if count > 1}


def _options_for_image(
    options: PipelineOptions,
    image_path: str,
    duplicate_stems: set[str],
) -> PipelineOptions:
    path = Path(image_path)
    if path.stem.lower() not in duplicate_stems:
        return options
    base_output_dir = Path(options.output_dir) if options.output_dir else path.parent
    unique_output_dir = base_output_dir / f"{path.stem}_{path.suffix.lower().lstrip('.')}"
    return replace(options, output_dir=str(unique_output_dir))
