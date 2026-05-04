from __future__ import annotations

import argparse
import io
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from manga_translator.pipeline import PipelineOptions, run_pipeline

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _ensure_utf8_stdout() -> None:
    encoding = (sys.stdout.encoding or "").lower().replace("_", "-")
    if encoding != "utf-8" and hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Manga Translation Pipeline")
    parser.add_argument("image", nargs="?", default="manga.webp", help="Path to manga image")
    parser.add_argument("--series", "-s", default=None, help="Series name for translation context")
    parser.add_argument("--input-dir", default=None, help="Directory of manga images to translate")
    parser.add_argument("--context", default=None, help="Freeform translation context or summary")
    parser.add_argument("--target-language", default="English", help="Target language for translations")
    parser.add_argument("--model", default=None, help="Gemini model name")
    parser.add_argument(
        "--api-key",
        default=None,
        help="Gemini API key for this local run; GEMINI_API_KEY is safer for shell use",
    )
    parser.add_argument("--font", default=None, help="Font path for rendered translations")
    parser.add_argument("--output-dir", default=None, help="Directory for translated output images")
    parser.add_argument("--no-cleaned", action="store_true", help="Do not write *_cleaned.png artifacts")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON results")
    args = parser.parse_args(argv)

    options = PipelineOptions(
        context=args.context,
        target_language=args.target_language,
        translator_model=args.model,
        api_key=args.api_key,
        font_path=args.font,
        output_dir=args.output_dir,
        save_cleaned=not args.no_cleaned,
    )
    image_paths = _resolve_image_paths(args)
    if not image_paths:
        target = args.input_dir if args.input_dir else args.image
        print(f"Error: '{target}' not found.")
        return 1

    outputs = []
    exit_code = 0
    duplicate_stems = _duplicate_stems(image_paths) if len(image_paths) > 1 else set()
    for index, image_path in enumerate(image_paths, start=1):
        image_options = _options_for_image(options, image_path, duplicate_stems)
        if not args.json and len(image_paths) > 1:
            print(f"[file] {index}/{len(image_paths)} {image_path}", flush=True)
        on_progress = None if args.json else lambda message: print(f"[progress] {message}", flush=True)
        try:
            results = run_pipeline(
                image_path,
                series_name=args.series,
                options=image_options if _has_explicit_options(image_options) else None,
                on_progress=on_progress,
            )
            outputs.append({"image": image_path, "results": list(results), "error": None})
        except Exception as exc:
            exit_code = 1
            outputs.append({"image": image_path, "results": [], "error": str(exc)})
            if not args.json:
                print(f"[error] {image_path}: {exc}", flush=True)

    if args.json:
        print(json.dumps(outputs, ensure_ascii=False, separators=(",", ":")))
        return exit_code

    for output in outputs:
        if output["error"] is not None:
            continue
        for index, result in enumerate(output["results"], start=1):
            print(f"[{index}] JA: {result['text']}")
            print(f"    EN: {result['translation']}")
    return exit_code


def _resolve_image_paths(args: argparse.Namespace) -> list[str]:
    if args.input_dir:
        input_dir = Path(args.input_dir)
        if not input_dir.is_dir():
            return []
        return [
            str(path)
            for path in sorted(input_dir.iterdir(), key=lambda item: item.name.lower())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

    if not os.path.exists(args.image):
        return []
    return [args.image]


def _has_explicit_options(options: PipelineOptions) -> bool:
    return (
        options.context is not None
        or options.target_language != "English"
        or options.translator_model is not None
        or options.api_key is not None
        or options.font_path is not None
        or options.output_dir is not None
        or options.save_cleaned is False
    )


def _duplicate_stems(image_paths: list[str]) -> set[str]:
    stem_counts: dict[str, int] = {}
    for image_path in image_paths:
        stem = Path(image_path).stem.lower()
        stem_counts[stem] = stem_counts.get(stem, 0) + 1
    return {stem for stem, count in stem_counts.items() if count > 1}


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


if __name__ == "__main__":
    raise SystemExit(main())
