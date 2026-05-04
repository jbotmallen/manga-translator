from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .types import TextRegion

DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"


@dataclass(frozen=True)
class VisionTranslation:
    original: str
    translation: str


@dataclass(frozen=True)
class VisionTranslationResult:
    translations: dict[str, VisionTranslation] | None
    reason: str


@dataclass(frozen=True)
class TranslationConfig:
    api_key: str | None = None
    model: str | None = None
    target_language: str = "English"
    context: str | None = None

    def effective_api_key(self) -> str:
        if self.api_key is not None:
            return self.api_key
        return load_gemini_key()

    def effective_model(self) -> str:
        if self.model is not None:
            return self.model
        return load_gemini_model()


def parse_json_object(text: str) -> dict[str, str]:
    return _string_values(_parse_json_dict(text))


def parse_vision_translation_json(text: str) -> dict[str, VisionTranslation]:
    value = _parse_json_dict(text)
    output: dict[str, VisionTranslation] = {}
    for key, item in value.items():
        if not isinstance(item, dict):
            raise ValueError("Expected vision JSON object values to be objects")
        translation = item.get("translation")
        if not isinstance(translation, str):
            raise ValueError("Expected vision translation values to be strings")
        original = item.get("original", "")
        if not isinstance(original, str):
            raise ValueError("Expected vision original values to be strings")
        output[str(key)] = VisionTranslation(original=original, translation=translation)
    return output


def _parse_json_dict(text: str) -> dict[object, object]:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned[3:-3].strip()

    decoder = json.JSONDecoder()
    for start in _json_object_starts(cleaned):
        try:
            value, _ = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value

    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _string_values(value: dict[object, object]) -> dict[str, str]:
    output: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(item, str):
            raise ValueError("Expected JSON object values to be strings")
        output[str(key)] = item
    return output


def _json_object_starts(text: str) -> list[int]:
    starts = [index for index, char in enumerate(text) if char == "{"]
    return starts or [0]


def _parse_env_line(line: str) -> str | None:
    parsed = _parse_env_assignment(line)
    if parsed is None:
        return None
    key, value = parsed
    if key != "GEMINI_API_KEY":
        return None
    return value


def _parse_env_assignment(line: str) -> tuple[str, str] | None:
    cleaned = line.strip()
    if not cleaned or cleaned.startswith("#"):
        return None
    if cleaned.startswith("export "):
        cleaned = cleaned[len("export ") :].strip()
    if "=" not in cleaned:
        return None

    key, value = cleaned.split("=", 1)
    return key.strip(), value.strip().strip('"').strip("'")


def load_gemini_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if api_key:
        return api_key

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return ""

    for line in env_path.read_text(encoding="utf-8").splitlines():
        value = _parse_env_line(line)
        if value is not None:
            return value
    return ""


def load_gemini_model() -> str:
    model = os.environ.get("GEMINI_MODEL", "").strip()
    if model:
        return model

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return DEFAULT_GEMINI_MODEL

    for line in env_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_assignment(line)
        if parsed is None:
            continue
        key, value = parsed
        if key == "GEMINI_MODEL" and value:
            return value
    return DEFAULT_GEMINI_MODEL


def translate_with_gemini(
    texts: dict[str, str],
    series_name: str | None = None,
    *,
    config: TranslationConfig | None = None,
) -> dict[str, str] | None:
    translation_config = config or TranslationConfig()
    api_key = translation_config.effective_api_key()
    if not api_key:
        return None

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=translation_config.effective_model(),
            config=types.GenerateContentConfig(
                system_instruction=_system_prompt(translation_config, series_name),
                temperature=0.3,
            ),
            contents=json.dumps(texts, ensure_ascii=False),
        )
        response_text = getattr(response, "text", "")
        if not response_text or not response_text.strip():
            return None
        return parse_json_object(response_text)
    except (json.JSONDecodeError, ValueError):
        return None
    except Exception:
        return None


def translate_page_image_with_gemini(
    image_path: str,
    regions: list[TextRegion],
    series_name: str | None = None,
    *,
    config: TranslationConfig | None = None,
) -> VisionTranslationResult:
    translation_config = config or TranslationConfig()
    api_key = translation_config.effective_api_key()
    if not api_key:
        return VisionTranslationResult(None, "GEMINI_API_KEY not configured")

    try:
        from google import genai
        from google.genai import types
        from PIL import Image
    except ImportError:
        return VisionTranslationResult(None, "google-genai or Pillow import failed")

    try:
        with Image.open(image_path) as image:
            prompt = _vision_prompt(regions, translation_config, series_name)
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=translation_config.effective_model(),
                config=types.GenerateContentConfig(temperature=0.2),
                contents=[prompt, image],
            )
    except Exception as exc:
        return VisionTranslationResult(None, f"Gemini vision request failed: {type(exc).__name__}: {exc}")

    response_text = getattr(response, "text", "")
    if not response_text or not response_text.strip():
        return VisionTranslationResult(None, "Gemini vision returned empty response")
    try:
        return VisionTranslationResult(parse_vision_translation_json(response_text), "ok")
    except (json.JSONDecodeError, ValueError) as exc:
        preview = response_text.strip().replace("\n", " ")[:160]
        return VisionTranslationResult(None, f"Gemini vision JSON parse failed: {exc}; response={preview!r}")


def _system_prompt(config: TranslationConfig, series_name: str | None) -> str:
    target_language = config.target_language
    context = _translation_context(config, series_name)
    context_line = f"\nTranslation context: {context}" if context else ""
    return f"""You are an expert manga translator specializing in Japanese to {target_language}.

Rules:
- Translate each line naturally as spoken dialogue, not literal word-for-word
- Keep tone and personality
- Keep translations concise to fit speech bubbles
- Do NOT add quotation marks around translations
- Preserve character names and terminology
- Respond only with a JSON object mapping the same IDs to {target_language} translations{context_line}
"""


def _translation_context(config: TranslationConfig, series_name: str | None) -> str:
    parts = []
    if series_name:
        parts.append(series_name)
    if config.context and config.context not in parts:
        parts.append(config.context)
    return "\n".join(parts)


def _vision_prompt(regions: list[TextRegion], config: TranslationConfig, series_name: str | None) -> str:
    region_lines = [
        f"- {region.id}: box={region.box.as_tuple()}, confidence={region.confidence:.3f}"
        for region in regions
    ]
    context = _translation_context(config, series_name)
    context_line = f"\nTranslation context: {context}" if context else ""
    return (
        f"Translate the full manga page image into natural {config.target_language} dialogue.\n"
        "Use manga reading order and the provided detected region IDs with approximate boxes.\n"
        "Return only a JSON object mapping each region ID to an object with keys "
        '"original" and "translation". Do not include prose, markdown, or extra keys.\n'
        "If original text is unclear, use an empty string for original, but still translate when possible."
        f"{context_line}\n\nRegions:\n"
        + "\n".join(region_lines)
    )


def translate_fallback(text: str, target_lang: str = "en") -> str:
    if not text.strip():
        return ""

    from deep_translator import GoogleTranslator

    return GoogleTranslator(source="ja", target=_fallback_language_code(target_lang)).translate(text)


def _fallback_language_code(target_lang: str) -> str:
    normalized = target_lang.strip().lower().replace("_", "-")
    language_codes = {
        "english": "en",
        "en": "en",
        "spanish": "es",
        "es": "es",
        "japanese": "ja",
        "ja": "ja",
        "french": "fr",
        "fr": "fr",
        "german": "de",
        "de": "de",
        "italian": "it",
        "it": "it",
        "portuguese": "pt",
        "pt": "pt",
        "korean": "ko",
        "ko": "ko",
        "chinese": "zh-CN",
        "simplified chinese": "zh-CN",
        "traditional chinese": "zh-TW",
        "zh-cn": "zh-CN",
        "zh-tw": "zh-TW",
    }
    return language_codes.get(normalized, target_lang)
