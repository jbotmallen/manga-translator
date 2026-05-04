from __future__ import annotations

from dataclasses import dataclass, replace
from inspect import Parameter, signature
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .detection import detect_bubbles as real_detect_bubbles
from .detection import generate_text_mask
from .geometry import associate_text_with_bubbles, deduplicate_bubbles, manga_reading_order
from .inpainting import clean_text_background
from .ocr import crop_box, load_ocr_model, recognize_crop
from .rendering import render_regions
from .translation import translate_fallback as real_translate_fallback
from .translation import translate_page_image_with_gemini
from .translation import translate_with_gemini
from .translation import VisionTranslationResult
from .translation import VisionTranslation
from .types import BubbleRegion, PageDocument, RenderedRegion, TextRegion

try:
    from .translation import TranslationConfig
except ImportError:

    @dataclass(frozen=True)
    class TranslationConfig:  # type: ignore[no-redef]
        context: str | None = None
        target_language: str = "English"
        model: str | None = None
        api_key: str | None = None


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class PipelineOptions:
    context: str | None = None
    target_language: str = "English"
    translator_model: str | None = None
    api_key: str | None = None
    font_path: str | None = None
    output_dir: str | None = None
    save_cleaned: bool = True


@dataclass
class PipelineServices:
    detect_bubbles: Callable[[str], list[BubbleRegion]]
    translate_page_image: Callable[[str, list[TextRegion], str | None], VisionTranslationResult]
    recognize_regions: Callable[[np.ndarray, list[TextRegion]], dict[str, str]]
    translate_texts: Callable[[dict[str, str], str | None], dict[str, str] | None]
    translate_fallback: Callable[[str], str]
    make_text_mask: Callable[[np.ndarray], np.ndarray]
    inpaint: Callable[[np.ndarray, np.ndarray, list[BubbleRegion] | None], np.ndarray]


@dataclass
class PipelineResult:
    document: PageDocument
    cleaned_image: np.ndarray
    translated_image: np.ndarray
    rendered_regions: list[RenderedRegion]


class PipelineOutputList(list[dict[str, object]]):
    def __init__(
        self,
        items: list[dict[str, object]],
        *,
        image_path: str,
        cleaned_path: str | None,
        translated_path: str,
    ) -> None:
        super().__init__(items)
        self.image_path = image_path
        self.cleaned_path = cleaned_path
        self.translated_path = translated_path


def default_services() -> PipelineServices:
    return PipelineServices(
        detect_bubbles=real_detect_bubbles,
        translate_page_image=translate_page_image_with_gemini,
        recognize_regions=recognize_regions_with_ocr,
        translate_texts=translate_with_gemini,
        translate_fallback=real_translate_fallback,
        make_text_mask=generate_text_mask,
        inpaint=clean_text_background,
    )


def recognize_regions_with_ocr(image_bgr: np.ndarray, regions: list[TextRegion]) -> dict[str, str]:
    processor, model = load_ocr_model()
    recognized: dict[str, str] = {}
    for region in regions:
        crop = crop_box(image_bgr, region.box)
        recognized[region.id] = recognize_crop(processor, model, crop)
    return recognized


def run_document_pipeline(
    image_path: str,
    series_name: str | None = None,
    options: PipelineOptions | None = None,
    services: PipelineServices | None = None,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    def report(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    active_services = services or default_services()
    active_options = _merge_pipeline_options(series_name, options)
    translation_config = _translation_config_from_options(active_options)
    translation_context = active_options.context
    report("Loading image")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    height, width = image.shape[:2]
    report("Detecting bubbles")
    raw_bubbles = active_services.detect_bubbles(image_path)
    bubbles = deduplicate_bubbles(raw_bubbles)
    report(f"Detected {len(bubbles)} bubble(s)")
    text_regions = [
        TextRegion(id=f"t{index}", box=bubble.box, confidence=bubble.confidence)
        for index, bubble in enumerate(bubbles, start=1)
    ]
    text_regions = manga_reading_order(text_regions)
    text_regions, bubbles = associate_text_with_bubbles(text_regions, bubbles)

    if not text_regions:
        cleaned_image = image.copy()
        translated_image, rendered_regions = render_regions(
            cleaned_image,
            text_regions,
            font_path=active_options.font_path,
        )
        document = PageDocument(
            image_path=image_path,
            width=width,
            height=height,
            text_regions=text_regions,
            bubbles=bubbles,
        )
        return PipelineResult(
            document=document,
            cleaned_image=cleaned_image,
            translated_image=translated_image,
            rendered_regions=rendered_regions,
        )

    report("Translating page with vision LLM")
    vision_result = _call_translate_page_image(
        active_services.translate_page_image,
        image_path,
        text_regions,
        translation_context,
        translation_config,
    )
    vision_translations = vision_result.translations
    if _has_complete_vision_translations(vision_translations, text_regions):
        report("Vision translation complete")
        for region in text_regions:
            vision_translation = vision_translations[region.id]
            region.source_text = vision_translation.original
            region.translated_text = vision_translation.translation
    else:
        report(f"Vision translation unavailable or incomplete ({vision_result.reason}); falling back to OCR")
        report(f"Running OCR for {len(text_regions)} region(s)")
        ocr_texts = active_services.recognize_regions(image, text_regions)
        for region in text_regions:
            region.source_text = ocr_texts.get(region.id, "")

        report("Translating text")
        source_texts = {region.id: region.source_text for region in text_regions}
        translations = _call_translate_texts(
            active_services.translate_texts,
            source_texts,
            translation_context,
            translation_config,
        )
        for region in text_regions:
            if translations is not None and region.id in translations:
                region.translated_text = translations[region.id]
            else:
                region.translated_text = _call_translate_fallback(
                    active_services.translate_fallback,
                    region.source_text,
                    active_options.target_language,
                )

    report("Generating text mask")
    text_mask = active_services.make_text_mask(image)
    report("Inpainting source text")
    cleaned_image = active_services.inpaint(image, text_mask, bubbles)
    report("Rendering translated text")
    translated_image, rendered_regions = render_regions(
        cleaned_image,
        text_regions,
        font_path=active_options.font_path,
    )

    document = PageDocument(
        image_path=image_path,
        width=width,
        height=height,
        text_regions=text_regions,
        bubbles=bubbles,
    )
    report("Pipeline complete")
    return PipelineResult(
        document=document,
        cleaned_image=cleaned_image,
        translated_image=translated_image,
        rendered_regions=rendered_regions,
    )


def _has_complete_vision_translations(
    vision_translations: dict[str, VisionTranslation] | None,
    text_regions: list[TextRegion],
) -> bool:
    if vision_translations is None:
        return False
    for region in text_regions:
        vision_translation = vision_translations.get(region.id)
        if vision_translation is None or not vision_translation.translation.strip():
            return False
    return True


def _merge_pipeline_options(
    series_name: str | None,
    options: PipelineOptions | None,
) -> PipelineOptions:
    if options is None:
        return PipelineOptions(context=series_name)
    if options.context is None and series_name is not None:
        return replace(options, context=series_name)
    return options


def _translation_config_from_options(options: PipelineOptions):
    return TranslationConfig(
        context=options.context,
        target_language=options.target_language,
        model=options.translator_model,
        api_key=options.api_key,
    )


def _call_translate_page_image(
    service: Callable[..., VisionTranslationResult],
    image_path: str,
    regions: list[TextRegion],
    context: str | None,
    config,
) -> VisionTranslationResult:
    if _accepts_config(service):
        return service(image_path, regions, context, config=config)
    return service(image_path, regions, context)


def _call_translate_texts(
    service: Callable[..., dict[str, str] | None],
    texts: dict[str, str],
    context: str | None,
    config,
) -> dict[str, str] | None:
    if _accepts_config(service):
        return service(texts, context, config=config)
    return service(texts, context)


def _call_translate_fallback(
    service: Callable[..., str],
    text: str,
    target_language: str,
) -> str:
    if _accepts_parameter(service, "target_lang") or _accepts_var_keyword(service):
        return service(text, target_lang=target_language)
    parameters = _callable_parameters(service)
    if len(parameters) >= 2:
        return service(text, target_language)
    return service(text)


def _accepts_config(service: Callable[..., object]) -> bool:
    return _accepts_parameter(service, "config") or _accepts_var_keyword(service)


def _accepts_parameter(service: Callable[..., object], name: str) -> bool:
    try:
        parameters = _callable_parameters(service)
    except (TypeError, ValueError):
        return False
    return any(parameter.name == name for parameter in parameters)


def _accepts_var_keyword(service: Callable[..., object]) -> bool:
    try:
        parameters = _callable_parameters(service)
    except (TypeError, ValueError):
        return False
    return any(parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters)


def _callable_parameters(service: Callable[..., object]):
    return list(signature(service).parameters.values())


def run_pipeline(
    image_path: str,
    series_name: str | None = None,
    options: PipelineOptions | None = None,
    services: PipelineServices | None = None,
    on_progress: ProgressCallback | None = None,
) -> PipelineOutputList:
    active_options = _merge_pipeline_options(series_name, options)
    result = run_document_pipeline(
        image_path,
        series_name=series_name,
        options=active_options,
        services=services,
        on_progress=on_progress,
    )
    source_path = Path(image_path)
    output_dir = Path(active_options.output_dir) if active_options.output_dir else source_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / source_path.stem
    cleaned_path = str(base.with_name(f"{base.name}_cleaned.png"))
    translated_path = str(base.with_name(f"{base.name}_translated.png"))
    written_cleaned_path: str | None = None
    if active_options.save_cleaned:
        if not cv2.imwrite(cleaned_path, result.cleaned_image):
            raise OSError(f"Could not write cleaned image: {cleaned_path}")
        written_cleaned_path = cleaned_path
    if not cv2.imwrite(translated_path, result.translated_image):
        if written_cleaned_path is not None:
            Path(written_cleaned_path).unlink(missing_ok=True)
        raise OSError(f"Could not write translated image: {translated_path}")

    return PipelineOutputList(
        [
            {
                "bbox": region.box.as_tuple(),
                "text": region.source_text,
                "translation": region.translated_text,
                "confidence": region.confidence,
                "bubble_id": region.bubble_id,
            }
            for region in result.document.text_regions
        ],
        image_path=image_path,
        cleaned_path=written_cleaned_path,
        translated_path=translated_path,
    )
