"""Main CLI entry point for PPTX translation.

Orchestrates: editable text translation + image text translation.

Usage:
    python translate_pptx.py japanese_edit_nonedit.pptx en
    python translate_pptx.py input.pptx zh-cn --output output.pptx
    python translate_pptx.py input.pptx en --skip-images --verbose
"""

import logging
import os
import sys
import time

from dotenv import load_dotenv
load_dotenv()

# Fix Windows console encoding for Japanese text
if sys.stdout.encoding and sys.stdout.encoding.lower().startswith("cp"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from pptx import Presentation

from config import TranslationConfig, parse_args, setup_logging
from image_utils import convert_to_png, is_processable_image
from pptx_text import extract_and_translate_text
from pptx_images import extract_images, replace_image
from image_translator import init_reference_app, translate_image

logger = logging.getLogger(__name__)


def _translate_fn_factory(source_lang: str, target_lang: str):
    """Create a translation function using deep_translator."""
    from deep_translator import GoogleTranslator

    def translate_fn(texts, source, target):
        if not texts:
            return []
        results = []
        for t in texts:
            translated = None
            for attempt in range(3):
                try:
                    # Create fresh translator per request to avoid stale connections
                    translator = GoogleTranslator(source=source, target=target)
                    r = translator.translate(t)
                    if r and "Error" in r and "Server Error" in r:
                        logger.warning(f"Translation error response, keeping original: '{t[:40]}'")
                        translated = t
                    else:
                        translated = r if r else t
                    break
                except Exception as e:
                    if attempt < 2:
                        wait = (attempt + 1) * 2
                        logger.debug(f"Retry {attempt + 1} for '{t[:40]}' after {wait}s: {e}")
                        time.sleep(wait)
                    else:
                        logger.warning(f"Translation failed for '{t[:40]}': {e}")
                        translated = t
            results.append(translated)
            # Small delay between requests to avoid rate limiting
            time.sleep(0.05)
        return results

    return translate_fn


def translate_editable_text(prs: Presentation, config: TranslationConfig) -> dict:
    """Phase 1: Translate all editable text in the presentation."""
    logger.info("=" * 60)
    logger.info("PHASE 1: Translating editable text")
    logger.info("=" * 60)

    translate_fn = _translate_fn_factory(config.source_lang, config.target_lang)
    stats = extract_and_translate_text(
        prs,
        source_lang=config.source_lang,
        target_lang=config.target_lang,
        translate_fn=translate_fn,
        translate_masters=config.translate_masters,
    )
    logger.info(f"Editable text: {stats}")
    return stats


def translate_image_text(prs: Presentation, config: TranslationConfig) -> dict:
    """Phase 2-4: Extract images, translate text in images, reinsert."""
    logger.info("=" * 60)
    logger.info("PHASE 2: Extracting images from PPTX")
    logger.info("=" * 60)

    images = extract_images(prs)
    if not images:
        logger.info("No images found in presentation")
        return {"images_total": 0, "images_translated": 0}

    # Initialize reference app for image processing
    logger.info("Initializing image translation pipeline...")
    init_reference_app(str(config.reference_app_dir))

    logger.info("=" * 60)
    logger.info(f"PHASE 3: Translating text in {len(images)} images")
    logger.info("=" * 60)

    translated_count = 0
    skipped_count = 0
    failed_count = 0

    for i, img in enumerate(images):
        progress = f"[{i + 1}/{len(images)}]"

        # Check if format is processable
        if not is_processable_image(img.content_type):
            logger.info(f"{progress} Skipping {img.content_type}: {img.shape_name}")
            skipped_count += 1
            continue

        # Convert to PNG if needed
        if img.content_type == "image/png":
            png_bytes = img.image_bytes
        elif img.content_type in ("image/jpeg", "image/gif"):
            png_bytes = convert_to_png(img.image_bytes, img.content_type)
        else:
            png_bytes = convert_to_png(img.image_bytes, img.content_type)

        if png_bytes is None:
            logger.info(f"{progress} Cannot convert {img.content_type}: {img.shape_name}")
            skipped_count += 1
            continue

        # Translate image text
        logger.info(
            f"{progress} Processing slide {img.slide_index + 1}: "
            f"{img.shape_name} ({img.content_type}, {len(img.image_bytes)} bytes)"
        )

        try:
            result = translate_image(
                png_bytes,
                source_lang=config.source_lang,
                target_lang=config.target_lang,
                use_docai=config.use_docai,
                mask_mode=config.inpaint_mask_mode,
            )
        except Exception as e:
            logger.error(f"{progress} Image translation failed: {e}")
            failed_count += 1
            continue

        if result is None:
            logger.info(f"{progress} No translatable text found")
            skipped_count += 1
        else:
            # Replace image in PPTX
            replace_image(img, result)
            translated_count += 1
            logger.info(f"{progress} Translated and replaced ({len(result)} bytes)")

        # Rate limiting for Vision API
        time.sleep(config.vision_api_delay)

    stats = {
        "images_total": len(images),
        "images_translated": translated_count,
        "images_skipped": skipped_count,
        "images_failed": failed_count,
    }
    logger.info(f"Image translation: {stats}")
    return stats


def main():
    config = parse_args()
    setup_logging(config.verbose)

    logger.info(f"Input:  {config.input_pptx}")
    logger.info(f"Output: {config.output_pptx}")
    logger.info(f"Translation: {config.source_lang} -> {config.target_lang}")
    logger.info(f"Translate text: {config.translate_text}")
    logger.info(f"Translate images: {config.translate_images}")
    logger.info(f"Use Document AI: {config.use_docai}")

    if not config.input_pptx.exists():
        logger.error(f"Input file not found: {config.input_pptx}")
        sys.exit(1)

    start_time = time.time()

    # Load presentation
    logger.info("Loading presentation...")
    prs = Presentation(str(config.input_pptx))
    logger.info(f"Loaded {len(prs.slides)} slides")

    all_stats = {}

    # Phase 1: Editable text
    if config.translate_text:
        text_stats = translate_editable_text(prs, config)
        all_stats.update(text_stats)

    # Phase 2-4: Image text
    if config.translate_images:
        image_stats = translate_image_text(prs, config)
        all_stats.update(image_stats)

    # Phase 5: Save
    logger.info("=" * 60)
    logger.info("PHASE 5: Saving translated presentation")
    logger.info("=" * 60)

    prs.save(str(config.output_pptx))
    elapsed = time.time() - start_time

    logger.info(f"Saved to: {config.output_pptx}")
    logger.info(f"Total time: {elapsed:.1f}s")
    logger.info(f"Stats: {all_stats}")
    print(f"\nDone! Output: {config.output_pptx} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
