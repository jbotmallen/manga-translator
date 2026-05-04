import shutil
import uuid
from pathlib import Path

import manga_pipeline


def test_legacy_module_exports_run_pipeline():
    assert callable(manga_pipeline.run_pipeline)


def test_main_returns_one_and_prints_error_when_image_missing(capsys):
    exit_code = manga_pipeline.main(["missing.png"])

    assert exit_code == 1
    assert capsys.readouterr().out == "Error: 'missing.png' not found.\n"


def test_main_forwards_series_and_prints_results(monkeypatch, capsys):
    calls = []

    def fake_run_pipeline(image, series_name=None, options=None, on_progress=None):
        calls.append((image, series_name, options, on_progress is not None))
        on_progress("Detecting bubbles")
        return [{"text": "こんにちは", "translation": "Hello"}]

    monkeypatch.setattr(manga_pipeline.os.path, "exists", lambda path: True)
    monkeypatch.setattr(manga_pipeline, "run_pipeline", fake_run_pipeline)

    exit_code = manga_pipeline.main(["page.png", "--series", "Test Series"])

    assert exit_code == 0
    assert calls == [("page.png", "Test Series", None, True)]
    assert capsys.readouterr().out == "[progress] Detecting bubbles\n[1] JA: こんにちは\n    EN: Hello\n"


def test_main_forwards_pipeline_options(monkeypatch):
    calls = []

    def fake_run_pipeline(image, series_name=None, options=None, on_progress=None):
        calls.append((image, series_name, options, on_progress is not None))
        return []

    monkeypatch.setattr(manga_pipeline.os.path, "exists", lambda path: True)
    monkeypatch.setattr(manga_pipeline, "run_pipeline", fake_run_pipeline)

    exit_code = manga_pipeline.main(
        [
            "page.png",
            "--context",
            "chapter summary",
            "--target-language",
            "Spanish",
            "--model",
            "gemini-test",
            "--api-key",
            "abc123",
            "--font",
            "fonts/test.ttf",
            "--output-dir",
            "out",
            "--no-cleaned",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    image, series_name, options, has_progress = calls[0]
    assert image == "page.png"
    assert series_name is None
    assert has_progress is True
    assert options.context == "chapter summary"
    assert options.target_language == "Spanish"
    assert options.translator_model == "gemini-test"
    assert options.api_key == "abc123"
    assert options.font_path == "fonts/test.ttf"
    assert options.output_dir == "out"
    assert options.save_cleaned is False


def test_main_processes_input_dir_in_sorted_image_order(monkeypatch, capsys):
    input_dir = Path(__file__).parents[1] / f".cli-test-pages-{uuid.uuid4().hex}"
    input_dir.mkdir()
    (input_dir / "b.webp").write_bytes(b"image")
    (input_dir / "a.png").write_bytes(b"image")
    (input_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    calls = []

    def fake_run_pipeline(image, series_name=None, options=None, on_progress=None):
        calls.append(image)
        return [{"text": image, "translation": "ok"}]

    try:
        monkeypatch.setattr(manga_pipeline, "run_pipeline", fake_run_pipeline)

        exit_code = manga_pipeline.main(["--input-dir", str(input_dir)])

        assert exit_code == 0
        assert calls == [str(input_dir / "a.png"), str(input_dir / "b.webp")]
        assert "[file] 1/2" in capsys.readouterr().out
    finally:
        shutil.rmtree(input_dir, ignore_errors=True)


def test_main_avoids_batch_output_dir_collisions_for_duplicate_stems(monkeypatch):
    input_dir = Path(__file__).parents[1] / f".cli-test-duplicates-{uuid.uuid4().hex}"
    input_dir.mkdir()
    (input_dir / "page.jpg").write_bytes(b"image")
    (input_dir / "page.png").write_bytes(b"image")
    output_dirs = []

    def fake_run_pipeline(image, series_name=None, options=None, on_progress=None):
        output_dirs.append(options.output_dir)
        return []

    try:
        monkeypatch.setattr(manga_pipeline, "run_pipeline", fake_run_pipeline)

        exit_code = manga_pipeline.main(["--input-dir", str(input_dir), "--output-dir", "out"])

        assert exit_code == 0
        assert output_dirs == [
            str(Path("out") / "page_jpg"),
            str(Path("out") / "page_png"),
        ]
    finally:
        shutil.rmtree(input_dir, ignore_errors=True)


def test_main_json_output_suppresses_progress_and_prints_json(monkeypatch, capsys):
    def fake_run_pipeline(image, series_name=None, options=None, on_progress=None):
        assert on_progress is None
        return [{"text": "こんにちは", "translation": "Hello"}]

    monkeypatch.setattr(manga_pipeline.os.path, "exists", lambda path: True)
    monkeypatch.setattr(manga_pipeline, "run_pipeline", fake_run_pipeline)

    exit_code = manga_pipeline.main(["page.png", "--json"])

    assert exit_code == 0
    assert capsys.readouterr().out == (
        '[{"image":"page.png","results":[{"text":"こんにちは","translation":"Hello"}],"error":null}]\n'
    )
