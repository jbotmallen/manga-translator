import builtins
import sys
from types import ModuleType, SimpleNamespace

import pytest

from manga_translator.translation import (
    TranslationConfig,
    VisionTranslation,
    VisionTranslationResult,
    _parse_env_line,
    parse_json_object,
    parse_vision_translation_json,
    translate_fallback,
    translate_page_image_with_gemini,
    translate_with_gemini,
)
from manga_translator.types import Box, TextRegion


def test_parse_json_object_accepts_plain_json():
    assert parse_json_object('{"1":"Hello"}') == {"1": "Hello"}


def test_parse_json_object_accepts_fenced_json():
    text = "```json\n{\"1\":\"Hello\"}\n```"
    assert parse_json_object(text) == {"1": "Hello"}


def test_parse_json_object_accepts_compact_fenced_json():
    assert parse_json_object('```json {"1":"Hello"} ```') == {"1": "Hello"}


def test_parse_json_object_extracts_json_from_model_prose():
    text = 'Here is the translation:\n{"1":"Hello"}\nHope this helps.'
    assert parse_json_object(text) == {"1": "Hello"}


def test_parse_json_object_skips_invalid_brace_before_valid_json():
    text = 'Note: {not json}\n{"1":"Hello"}'
    assert parse_json_object(text) == {"1": "Hello"}


def test_parse_json_object_rejects_non_string_values():
    with pytest.raises(ValueError):
        parse_json_object('{"1": null}')


def test_parse_vision_translation_json_accepts_nested_entries():
    text = '{"t1":{"original":"こんにちは","translation":"Hello"},"t2":{"translation":"Bye"}}'

    assert parse_vision_translation_json(text) == {
        "t1": VisionTranslation(original="こんにちは", translation="Hello"),
        "t2": VisionTranslation(original="", translation="Bye"),
    }


def test_parse_vision_translation_json_extracts_json_from_model_prose():
    text = 'Here is the JSON:\n{"t1":{"translation":"Hello"}}\nDone.'

    assert parse_vision_translation_json(text) == {
        "t1": VisionTranslation(original="", translation="Hello"),
    }


def test_parse_vision_translation_json_rejects_non_string_translation():
    with pytest.raises(ValueError):
        parse_vision_translation_json('{"t1":{"translation":null}}')


def test_parse_vision_translation_json_rejects_non_object_entries():
    with pytest.raises(ValueError):
        parse_vision_translation_json('{"t1":"Hello"}')


def test_vision_translation_result_carries_failure_reason():
    result = VisionTranslationResult(None, "missing key")

    assert result.translations is None
    assert result.reason == "missing key"


def test_parse_env_line_accepts_whitespace_and_export():
    assert _parse_env_line('GEMINI_API_KEY = "abc"') == "abc"
    assert _parse_env_line("export GEMINI_API_KEY=abc") == "abc"
    assert _parse_env_line("OTHER_KEY=abc") is None


def test_translate_with_gemini_returns_none_on_import_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "google" or name.startswith("google."):
            raise ImportError("google.genai unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("manga_translator.translation.load_gemini_key", lambda: "abc")
    monkeypatch.setattr(builtins, "__import__", fake_import)

    assert translate_with_gemini({"1": "こんにちは"}) is None


def test_translate_with_gemini_returns_none_on_api_error(monkeypatch):
    _install_fake_genai(monkeypatch, error=RuntimeError("API failed"))
    monkeypatch.setattr("manga_translator.translation.load_gemini_key", lambda: "abc")

    assert translate_with_gemini({"1": "こんにちは"}) is None


def test_translate_with_gemini_returns_none_on_empty_response(monkeypatch):
    _install_fake_genai(monkeypatch, response_text="")
    monkeypatch.setattr("manga_translator.translation.load_gemini_key", lambda: "abc")

    assert translate_with_gemini({"1": "こんにちは"}) is None


def test_translate_with_gemini_returns_none_on_invalid_json(monkeypatch):
    _install_fake_genai(monkeypatch, response_text="not json")
    monkeypatch.setattr("manga_translator.translation.load_gemini_key", lambda: "abc")

    assert translate_with_gemini({"1": "こんにちは"}) is None


def test_translate_with_gemini_uses_gemini_3_flash_preview_by_default(monkeypatch):
    calls = _install_fake_genai(monkeypatch)
    monkeypatch.setattr("manga_translator.translation.load_gemini_key", lambda: "abc")

    assert translate_with_gemini({"1": "こんにちは"}) == {"1": "Hello"}
    assert calls[0]["model"] == "gemini-3-flash-preview"


def test_translate_with_gemini_explicit_model_overrides_env_default(monkeypatch):
    calls = _install_fake_genai(monkeypatch)
    monkeypatch.setattr("manga_translator.translation.load_gemini_key", lambda: "env-key")
    monkeypatch.setattr("manga_translator.translation.load_gemini_model", lambda: "env-model")

    result = translate_with_gemini(
        {"1": "こんにちは"},
        config=TranslationConfig(model="explicit-model"),
    )

    assert result == {"1": "Hello"}
    assert calls[0]["model"] == "explicit-model"


def test_translate_with_gemini_passes_explicit_api_key_to_client(monkeypatch):
    calls = _install_fake_genai(monkeypatch)
    monkeypatch.setattr("manga_translator.translation.load_gemini_key", lambda: "env-key")

    assert translate_with_gemini(
        {"1": "こんにちは"},
        config=TranslationConfig(api_key="explicit-key"),
    ) == {"1": "Hello"}
    assert calls.clients == ["explicit-key"]


def test_translate_with_gemini_includes_target_language_and_context(monkeypatch):
    calls = _install_fake_genai(monkeypatch)

    assert translate_with_gemini(
        {"1": "こんにちは"},
        config=TranslationConfig(
            api_key="explicit-key",
            target_language="Spanish",
            context="Use casual gamer slang.",
        ),
    ) == {"1": "Hello"}

    instruction = calls[0]["config"].kwargs["system_instruction"]
    assert "Japanese to Spanish" in instruction
    assert "Spanish translations" in instruction
    assert "Translation context: Use casual gamer slang." in instruction


def test_translate_with_gemini_deduplicates_legacy_and_config_context(monkeypatch):
    calls = _install_fake_genai(monkeypatch)

    assert translate_with_gemini(
        {"1": "こんにちは"},
        series_name="Legacy Series",
        config=TranslationConfig(api_key="explicit-key", context="Legacy Series"),
    ) == {"1": "Hello"}

    instruction = calls[0]["config"].kwargs["system_instruction"]
    assert instruction.count("Legacy Series") == 1


def test_translate_page_image_with_gemini_includes_target_language_and_context(monkeypatch):
    calls = _install_fake_genai(
        monkeypatch,
        response_text='{"r1":{"original":"こんにちは","translation":"Hola"}}',
    )
    _install_fake_pil(monkeypatch)

    result = translate_page_image_with_gemini(
        "page.png",
        [TextRegion(id="r1", box=Box(1, 2, 3, 4), confidence=0.95)],
        config=TranslationConfig(
            api_key="explicit-key",
            target_language="Spanish",
            context="Use casual gamer slang.",
        ),
    )

    assert result.reason == "ok"
    prompt = calls[0]["contents"][0]
    assert "natural Spanish dialogue" in prompt
    assert "Translation context: Use casual gamer slang." in prompt


def test_translate_fallback_accepts_common_target_language_names(monkeypatch):
    calls = []

    class FakeGoogleTranslator:
        def __init__(self, source, target):
            calls.append((source, target))

        def translate(self, text):
            return f"translated {text}"

    module = ModuleType("deep_translator")
    module.GoogleTranslator = FakeGoogleTranslator
    monkeypatch.setitem(sys.modules, "deep_translator", module)

    assert translate_fallback("こんにちは", target_lang="Spanish") == "translated こんにちは"
    assert calls == [("ja", "es")]


def _install_fake_genai(monkeypatch, response_text='{"1":"Hello"}', error=None):
    class Calls(list):
        pass

    calls = Calls()
    calls.clients = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            if error:
                raise error
            return SimpleNamespace(text=response_text)

    class FakeClient:
        def __init__(self, api_key):
            calls.clients.append(api_key)
            self.models = FakeModels()

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    google_module = ModuleType("google")
    genai_module = ModuleType("google.genai")
    types_module = ModuleType("google.genai.types")
    genai_module.Client = FakeClient
    genai_module.types = types_module
    types_module.GenerateContentConfig = FakeConfig
    google_module.genai = genai_module

    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_module)
    return calls


def _install_fake_pil(monkeypatch):
    class FakeImage:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    image_module = ModuleType("PIL.Image")
    image_module.open = lambda image_path: FakeImage()

    pil_module = ModuleType("PIL")
    pil_module.Image = image_module

    monkeypatch.setitem(sys.modules, "PIL", pil_module)
    monkeypatch.setitem(sys.modules, "PIL.Image", image_module)
