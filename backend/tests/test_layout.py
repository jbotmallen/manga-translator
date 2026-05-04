from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from manga_translator.layout import fit_text_to_box, load_font, wrap_text
from manga_translator.types import Box

FONT_PATH = Path(__file__).resolve().parents[1] / "fonts" / "CCWildWords Roman.ttf"


def _draw():
    return ImageDraw.Draw(Image.new("RGB", (400, 300), "white"))


def _font(size):
    return ImageFont.truetype(FONT_PATH, size)


def test_wrap_text_splits_long_sentence():
    draw = _draw()
    lines = wrap_text("This is a translated manga sentence", _font(18), 120, draw)

    assert len(lines) > 1
    assert all(draw.textlength(line, font=_font(18)) <= 120 for line in lines)


def test_wrap_text_does_not_emit_overwide_hyphenated_line():
    draw = _draw()
    font = _font(18)
    max_width = int(draw.textlength("W", font=font))

    lines = wrap_text("WW", font, max_width, draw)

    assert lines == ["W", "W"]
    assert all(draw.textlength(line, font=font) <= max_width for line in lines)


def test_load_font_finds_repo_font_when_cwd_changes(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parent)

    font = load_font(18)

    assert Path(font.path) == FONT_PATH


def test_fit_text_to_box_returns_largest_fitting_font():
    draw = _draw()
    result = fit_text_to_box(
        text="I made it in time!",
        box=Box(0, 0, 180, 90),
        draw=draw,
        font_path=str(FONT_PATH),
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
        font_path=str(FONT_PATH),
        min_size=18,
        max_size=18,
    )

    assert result.overflow is True
    assert result.font_size == 18
