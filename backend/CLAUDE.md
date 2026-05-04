# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Activate venv first (Windows): `venv\Scripts\activate` (bash on Windows: `source venv/Scripts/activate`).

- Install deps: `pip install -r requirements.txt`
- Run pipeline (single image): `python manga_pipeline.py <image>` (default `manga.webp`)
- Batch directory: `python manga_pipeline.py --input-dir pages --output-dir translated`
- Machine-readable output: add `--json`
- Skip cleaned artifact: `--no-cleaned`
- Override Gemini: `--model <name>` / `--api-key <key>` (env `GEMINI_API_KEY` preferred)
- Tests: `pytest`
- Single test file: `pytest tests/test_pipeline_contract.py`
- Single test: `pytest tests/test_pipeline_contract.py::<name>`

`GEMINI_API_KEY` loaded from `.env` (gitignored — copy `.env.example` to `.env` and fill in locally).

## Architecture

Pipeline orchestrator + swappable services. Entry: `manga_pipeline.py` → `manga_translator.pipeline.run_pipeline`.

`run_document_pipeline` is the core flow; `run_pipeline` wraps it with disk I/O (writes `*_cleaned.png` and `*_translated.png` next to source unless `output_dir` set).

Stages (in `manga_translator/`):
1. **detection.py** — YOLOv8 bubble detection (`ogkalu/comic-speech-bubble-detector-yolov8m`, cached under `models/`, downloaded via `huggingface_hub` if absent). Also exposes `generate_text_mask` which delegates to vendored `lib/comic-text-detector` (CTD model at `lib/comic-text-detector/data/comictextdetector.pt`).
2. **geometry.py** — dedup overlapping bubbles, manga right-to-left/top-to-bottom reading order, associate text regions with bubbles.
3. **translation.py** — primary path: Gemini vision (`translate_page_image_with_gemini`) translates whole page in one call. Fallback: per-region OCR (TrOCR via `ocr.py`) + `translate_with_gemini` text-only call, with `deep-translator` as last resort (`translate_fallback`).
4. **inpainting.py** — `simple-lama-inpainting` to clean source text using mask from CTD.
5. **rendering.py** — draw translations into bubbles using fonts from `fonts/`.

`PipelineServices` dataclass holds all stage callables; `default_services()` wires real implementations. Tests substitute fakes via this seam (see `test_pipeline_contract.py`, `test_pipeline_outputs.py`). `_call_translate_*` helpers in `pipeline.py` introspect service signatures so legacy services without `config` kwargs still work — preserve this when modifying signatures.

Data model in `types.py`: `Box`, `BubbleRegion`, `TextRegion` (mutable, gets `source_text`/`translated_text` filled in-place), `PageDocument`, `RenderedRegion`.

`PipelineOptions` (frozen dataclass) carries user-tunable knobs; `_merge_pipeline_options` lets `series_name` populate `context` when caller didn't set it. `TranslationConfig` is the translation-layer view of options.

Vision translation is preferred — only falls back to OCR+translate if vision returns incomplete map (missing or empty translation per region id). The fallback path still uses Gemini for text translation; `deep-translator` only triggers when the Gemini text call also fails.

## Layout notes

- `lib/comic-text-detector/` is a vendored third-party dep imported lazily by `generate_text_mask` (sys.path injection). Has `np.bool8` shim for newer NumPy.
- `models/` holds locally cached weights (`comic-speech-bubble-detector.pt`, `yolo26n.pt`).
- `pages/` sample inputs, `translated/` and `out/` are output dirs from prior runs.
- `.pytest_tmp`, `.pytest-tmp`, `pytest_tmp`, `pytest-cache-files-*` are test scratch dirs — ignore.
