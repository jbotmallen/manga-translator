# MangaSync — Manga Translator

A local desktop application that translates manga pages from Japanese into other languages, end-to-end: detect speech bubbles, recognize text, translate with context, erase the original Japanese, and render the new translation back into the page.

The desktop UI is built with **PySide6**. The translation pipeline is a Python library that the UI calls directly — no separate server, no cloud upload of intermediate files.

---

## Table of Contents

- [What it does](#what-it-does)
- [Use cases](#use-cases)
- [How the pipeline works](#how-the-pipeline-works)
- [System requirements](#system-requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the desktop app](#running-the-desktop-app)
- [Running from the CLI](#running-from-the-cli)
- [Output files](#output-files)
- [Privacy and data flow](#privacy-and-data-flow)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## What it does

Drop in a manga page (or a folder of pages). The app:

1. Finds every speech bubble.
2. Reads the Japanese inside each bubble.
3. Translates the whole page in one shot using Google Gemini, keeping page context.
4. Erases the original text using inpainting.
5. Draws the translated text back into each bubble, fitted and stroked for readability.

You get a clean **`*_translated.png`** for each input page, plus an optional **`*_cleaned.png`** with the original text removed.

---

## Use cases

- **Personal reading** of untranslated manga chapters in a language you understand.
- **Translation drafts** for fan translators — the AI output is a starting point, not a finished script.
- **Comparison studies** of machine vs. human translation choices on the same page.
- **Batch processing** of an entire chapter folder with one command.
- **Custom rendering** — supply your own font (`backend/fonts/` directory) for stylistic control.

> This tool exists for personal, research, and educational use. Do not redistribute translations of copyrighted material you do not own.

---

## How the pipeline works

```mermaid
flowchart TD
    A[Input image<br/>JPG / PNG / WEBP] --> B[Bubble detection<br/>YOLOv8]
    B --> C[Reading-order sort<br/>right-to-left, top-to-bottom]
    C --> D{Gemini Vision<br/>available?}
    D -->|yes| E[Whole-page<br/>vision translation]
    D -->|no / incomplete| F[Per-bubble OCR<br/>TrOCR]
    F --> G[Gemini text translation]
    G -->|fails| H[Google Translate<br/>fallback]
    E --> I[Text-mask generation<br/>comic-text-detector]
    G --> I
    H --> I
    I --> J[LaMa inpainting<br/>erase Japanese]
    J --> K[Render translated text<br/>fit + stroke + center]
    K --> L[Save *_cleaned.png<br/>and *_translated.png]
```

**Stages — text version:**

1. **Detection** — YOLOv8 model `ogkalu/comic-speech-bubble-detector-yolov8m` finds speech bubbles. Cached locally under `backend/models/`.
2. **Geometry** — overlapping detections are deduplicated; bubbles are sorted in manga reading order (right→left, top→bottom).
3. **Translation (primary)** — the entire page image plus the list of bubble IDs is sent to Gemini in one request. Gemini returns `{id: {original, translation}}`.
4. **Translation (fallback)** — if vision returns an incomplete map, each bubble is OCR'd individually with TrOCR, then translated as text via Gemini, with `deep-translator` (Google Translate scraper) as a last resort.
5. **Inpainting** — `comic-text-detector` produces a precise text mask; `simple-lama-inpainting` erases the masked pixels.
6. **Rendering** — translated text is fitted into each bubble box with binary search on font size, then drawn centered with a white stroke for legibility.

---

## System requirements

| Item | Recommended |
|------|-------------|
| OS | Windows 10/11 (primary), Linux, macOS |
| Python | 3.10 or newer |
| RAM | 8 GB minimum, 16 GB for batch jobs |
| Disk | ~3 GB free (model weights + virtualenv) |
| GPU | Optional. CPU-only works; GPU speeds up YOLO/LaMa noticeably |
| Network | Required first run (model download) and per page (Gemini API call) |

You also need a **Google Gemini API key** (free tier is sufficient for most personal use). Get one at https://aistudio.google.com/apikey.

---

## Installation

```mermaid
flowchart LR
    A[Clone repo] --> B[Create venv]
    B --> C[Install backend deps]
    C --> D[Install desktop dep<br/>PySide6]
    D --> E[Copy .env.example<br/>to .env]
    E --> F[Paste Gemini key]
    F --> G[Run desktop app]
    G -.first run only.-> H[Models auto-download<br/>~500 MB]
```

### Step-by-step (Windows / PowerShell)

```powershell
# 1. Clone
git clone https://github.com/<your-account>/manga-translator.git
cd manga-translator

# 2. Create and activate a virtual environment
cd backend
python -m venv venv
.\venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
pip install -r ..\desktop\requirements.txt

# 4. Configure your API key
copy .env.example .env
# open .env in a text editor and paste your GEMINI_API_KEY
```

### Step-by-step (Linux / macOS)

```bash
git clone https://github.com/<your-account>/manga-translator.git
cd manga-translator/backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -r ../desktop/requirements.txt
cp .env.example .env
# edit .env, paste GEMINI_API_KEY
```

---

## Configuration

`backend/.env` (copied from `.env.example`):

```
GEMINI_API_KEY=your-key-here
# Optional override:
# GEMINI_MODEL=gemini-3-flash-preview
```

| Variable | Purpose | Default |
|----------|---------|---------|
| `GEMINI_API_KEY` | Auth for Gemini Vision and text translation | (required) |
| `GEMINI_MODEL` | Model name | `gemini-3-flash-preview` |

The CLI also accepts `--api-key` and `--model` flags, but the `.env` file is preferred so the key never lands in shell history.

---

## Running the desktop app

```powershell
cd manga-translator
.\backend\venv\Scripts\python.exe -m desktop.main
```

```mermaid
flowchart LR
    A[Launch app] --> B[Add images<br/>or folder]
    B --> C[Set series / context<br/>target language, font]
    C --> D[Click Translate]
    D --> E[Per-file progress<br/>+ live logs]
    E --> F[Preview tabs:<br/>Original / Cleaned / Translated]
    F --> G[Outputs saved<br/>next to source<br/>or to chosen folder]
```

**The UI lets you:**

- Add individual images or whole folders.
- Choose an output folder (or write next to source).
- Set a series name / freeform context that gets passed to Gemini for terminology consistency.
- Pick target language, model, and an override API key for one session.
- Pick a custom font from `backend/fonts/` (or any `.ttf` / `.otf`).
- Toggle whether `*_cleaned.png` artifacts are kept.
- Watch a queue of files with progress and a live log pane.
- Flip through Original / Cleaned / Translated previews per file.

---

## Running from the CLI

```powershell
# Single image
.\backend\venv\Scripts\python.exe backend\manga_pipeline.py path\to\page.webp

# Whole folder
.\backend\venv\Scripts\python.exe backend\manga_pipeline.py `
    --input-dir path\to\chapter `
    --output-dir path\to\out `
    --series "Chainsaw Man"

# Machine-readable output
.\backend\venv\Scripts\python.exe backend\manga_pipeline.py page.webp --json
```

| Flag | Description |
|------|-------------|
| `image` (positional) | Single image path. Default: `manga.webp`. |
| `--input-dir` | Process every supported image in a directory. |
| `--output-dir` | Where to write `*_cleaned.png` / `*_translated.png`. |
| `--series`, `-s` | Series name → injected into the translation prompt. |
| `--context` | Freeform extra context (character notes, prior plot, etc.). |
| `--target-language` | Default `English`. Accepts language names or ISO codes. |
| `--model` | Override `GEMINI_MODEL` for this run. |
| `--api-key` | Override `GEMINI_API_KEY` for this run (avoid in shared shells). |
| `--font` | Path to a `.ttf` / `.otf` for rendered text. |
| `--no-cleaned` | Skip writing the cleaned (text-erased) artifact. |
| `--json` | Print results as a single JSON document. |

Supported input extensions: `.bmp .jpg .jpeg .png .tif .tiff .webp`.

---

## Output files

For input `page01.webp`, the pipeline writes:

| File | Description |
|------|-------------|
| `page01_cleaned.png` | Original page with Japanese text inpainted away. Skip with `--no-cleaned`. |
| `page01_translated.png` | Final page with translated text drawn into each bubble. |

When the input directory contains files with the same stem but different extensions, each gets its own subfolder to avoid collisions.

---

## Privacy and data flow

```mermaid
flowchart LR
    A[Your image] --> B[Local Python pipeline]
    B --> C{Gemini call}
    C -->|primary| D[Google Gemini API<br/>full page image + prompt]
    C -->|text fallback| E[Google Gemini API<br/>OCR'd Japanese only]
    D --> F[Translation JSON]
    E --> F
    F --> B
    B -.fallback only.-> G[Google Translate<br/>via deep-translator]
    B --> H[Local disk only<br/>cleaned + translated PNG]
```

- **Detection, OCR, mask generation, and inpainting all run locally.** Model weights are downloaded once and stored under `backend/models/` and `backend/lib/comic-text-detector/data/`.
- **Translation calls Gemini.** The whole-page path uploads the image plus a small JSON prompt. The fallback text path uploads only the OCR'd Japanese.
- **`deep-translator`** (last-resort fallback) is an unofficial scraper of Google Translate's web endpoint. It only triggers if Gemini fails twice. You can avoid it by leaving Gemini configured.
- Nothing else is sent off-machine. The app does not phone home.

Do not feed the pipeline material you are not licensed to share with Google.

---

## Limitations

- Bubble detection uses bounding boxes, not exact balloon polygons. Irregular bubbles may show small artifacts at the edges.
- Connected / split bubbles are not auto-routed — each detected box is treated independently.
- Text fitting shrinks and wraps first; overflow is **marked** rather than drawn outside the bubble. Very long translations in tiny bubbles may render at the minimum font size.
- Vertical Japanese text is detected as horizontal regions; visual reading order is approximated, not parsed from layout.
- First run downloads ~500 MB of model weights. Plan for that on metered connections.
- CPU-only inference works but is slower per page than GPU; expect tens of seconds per page on a modern laptop CPU.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `PySide6 is not installed` on launch | Desktop dep missing | `pip install -r desktop/requirements.txt` inside the activated venv |
| `Gemini vision returned empty response` | API key missing, quota exceeded, or model name wrong | Check `.env`, confirm key at AI Studio, try `--model gemini-3-flash-preview` |
| All translations come from Google Translate (low quality) | Gemini path failed silently | Inspect the desktop log pane — it prints the failure reason |
| Models fail to download | Network or Hugging Face outage | Retry; or download `comic-speech-bubble-detector.pt` manually into `backend/models/` |
| Test discovery error on `pytest-cache-files-*` dir | Stale Windows scratch dir from a prior run | Delete the offending folder; it is gitignored |
| Garbled non-ASCII output in terminal | Console codepage | The CLI auto-switches stdout to UTF-8 — if your shell still mangles it, redirect to a file |

---

## License

GPL-3.0. See [`LICENSE`](backend/LICENSE).

This project vendors [`comic-text-detector`](https://github.com/dmMaze/comic-text-detector) (GPL-3.0) under `backend/lib/comic-text-detector/`. See [`backend/NOTICE`](backend/NOTICE) for full third-party attributions.

Models downloaded at runtime are subject to their own licenses on Hugging Face.

---

## Security

See [`backend/SECURITY.md`](backend/SECURITY.md) for the disclosure policy and notes on pickle deserialization risk for `.pt` model files.
