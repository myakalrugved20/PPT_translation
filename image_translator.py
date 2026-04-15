"""Image text translation pipeline: OCR -> translate -> inpaint -> overlay."""

import io
import logging
import os
import time
from pathlib import Path

import image_ops as _ref_app

logger = logging.getLogger(__name__)


def init_reference_app(reference_app_dir: str = ""):
    """No-op kept for backwards compatibility; image_ops is imported directly."""
    pass


def translate_image(
    image_bytes: bytes,
    source_lang: str,
    target_lang: str,
    use_docai: bool = False,
    mask_mode: str = "precise",
) -> bytes | None:
    """Full image translation pipeline.

    Args:
        image_bytes: Raw image bytes (PNG/JPEG)
        source_lang: Source language code
        target_lang: Target language code
        use_docai: Whether to use Document AI for font style detection
        mask_mode: Inpainting mask mode ("precise" or "fill")

    Returns:
        PNG bytes of translated image, or None if no text detected.
    """
    from PIL import Image

    # 1. Open image
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        logger.warning(f"Failed to open image: {e}")
        return None

    # Skip very small images (likely icons/decorations)
    if image.width * image.height < 5000:
        logger.debug(f"Skipping tiny image ({image.width}x{image.height})")
        return None

    # 2. OCR
    try:
        regions = _ref_app.detect_text(image_bytes)
    except Exception as e:
        logger.warning(f"OCR failed: {e}")
        return None

    if not regions:
        logger.debug("No text detected in image")
        return None

    logger.info(f"Detected {len(regions)} text regions in {image.width}x{image.height} image")

    # 3. Translate
    texts = [r["text"] for r in regions]
    try:
        translated = _ref_app.translate_texts(texts, source_lang, target_lang)
    except Exception as e:
        logger.warning(f"Translation failed: {e}")
        return None

    # Check if any text actually changed
    if all(t == o for t, o in zip(translated, texts)):
        logger.debug("No text changed after translation, skipping")
        return None

    # 4. Document AI style detection (optional)
    docai_styles = None
    if use_docai:
        try:
            png_buf = io.BytesIO()
            image.save(png_buf, format="PNG")
            docai_styles = _ref_app.detect_font_styles_docai(png_buf.getvalue())
        except Exception as e:
            logger.warning(f"Document AI style detection failed: {e}")

    # 5. Inpaint (remove original text)
    try:
        inpainted = _ref_app.inpaint_sequential(image, regions, mask_mode=mask_mode)
    except Exception as e:
        logger.warning(f"Inpainting failed: {e}")
        return None

    # 6. Build layer metadata for text rendering
    layers = _build_layers(
        image, inpainted, regions, texts, translated,
        target_lang, docai_styles
    )

    if not layers:
        logger.debug("No renderable layers produced")
        return None

    # 7. Normalize font sizes for spatially grouped regions
    try:
        _ref_app._normalize_font_sizes(layers, target_lang=target_lang)
    except Exception as e:
        logger.warning(f"Font normalization failed: {e}")

    # 8. Render translated text onto inpainted image
    try:
        result = _ref_app.render_layers_on_image(inpainted, layers, target_lang)
    except Exception as e:
        logger.warning(f"Text rendering failed: {e}")
        return None

    # 9. Export as PNG
    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return buf.getvalue()


def _build_layers(
    image, inpainted, regions, original_texts, translated_texts,
    target_lang, docai_styles
):
    """Build layer metadata for each translated text region."""
    import math

    layers = []

    for region, orig_text, trans_text in zip(regions, original_texts, translated_texts):
        verts = region["vertices"]
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        x, y = min(xs), min(ys)
        w, h = max(xs) - x, max(ys) - y

        if w <= 0 or h <= 0:
            continue

        # Style analysis
        try:
            style = _ref_app.analyze_text_style(
                image, inpainted, verts,
                docai_styles=docai_styles,
                region_text=orig_text,
            )
        except Exception as e:
            logger.debug(f"Style analysis failed for region: {e}")
            style = {
                "color": (0, 0, 0),
                "is_bold": False,
                "is_italic": False,
                "is_underline": False,
                "font_family": "sans-serif",
                "_docai_font_size": None,
            }

        # Rotation and box dimensions
        angle = _ref_app._calc_rotation(verts)
        fit_w, fit_h = w, h
        if abs(angle) > 3 and len(verts) >= 4:
            rot_w, rot_h = _ref_app._rotated_box_dims(verts)
            fit_w = max(rot_w, 10)
            fit_h = max(rot_h, 10)

        # Font size estimation and fitting
        docai_fs = style.get("_docai_font_size")
        orig_fs = _ref_app._estimate_original_font_size(
            orig_text, fit_h,
            region.get("word_height", 0),
            docai_font_size=docai_fs,
        )
        font_size = _ref_app._fit_font_size(
            trans_text, target_lang, fit_w, fit_h,
            bold=style["is_bold"], max_size=orig_fs,
        )

        # Color
        color = style["color"]
        hex_color = "#{:02x}{:02x}{:02x}".format(*color)

        # Alignment
        alignment = _ref_app._detect_alignment(x, w, image.width)

        # Style spans from Document AI
        style_spans = None
        if docai_styles:
            try:
                style_spans = _ref_app.match_region_style_spans(orig_text, docai_styles)
            except Exception:
                pass

        layers.append({
            "text": trans_text,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "fontSize": font_size,
            "originalFontSize": orig_fs,
            "color": hex_color,
            "fontWeight": "bold" if style["is_bold"] else "normal",
            "fontStyle": "italic" if style["is_italic"] else "normal",
            "underline": style["is_underline"],
            "fontFamily": style["font_family"],
            "alignment": alignment,
            "angle": angle,
            "opacity": 1.0,
            "styleSpans": style_spans,
            # For font normalization
            "translatedText": trans_text,
            "fitWidth": fit_w,
            "fitHeight": fit_h,
            "bold": style["is_bold"],
            "italic": style["is_italic"],
        })

    return layers
