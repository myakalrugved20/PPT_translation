"""Background batch processing with retry logic and SSE progress streaming."""

import asyncio
import io
import json
import logging
import time
from pathlib import Path

from PIL import Image

import session_manager as sm
from translator import translate_batch, translate_single
import image_ops

logger = logging.getLogger(__name__)

# Per-session SSE queues
_progress_queues: dict[str, list[asyncio.Queue]] = {}


async def emit_event(session_id: str, event_type: str, data: dict):
    """Send an SSE event to all listeners for this session."""
    queues = _progress_queues.get(session_id, [])
    event = {"type": event_type, "data": data}
    for q in queues:
        await q.put(event)


def register_listener(session_id: str) -> asyncio.Queue:
    """Register a new SSE listener for a session."""
    q = asyncio.Queue()
    _progress_queues.setdefault(session_id, []).append(q)
    return q


def unregister_listener(session_id: str, q: asyncio.Queue):
    """Remove an SSE listener."""
    queues = _progress_queues.get(session_id, [])
    if q in queues:
        queues.remove(q)


async def process_session(session_id: str):
    """Process all slides: translate text + OCR/translate/inpaint images.

    This runs as a background asyncio task.
    """
    session = sm.load_session(session_id)
    session["processing_status"] = "processing"
    sm.save_session(session_id, session)
    session_dir = sm.get_session_dir(session_id)

    source_lang = session["source_lang"]
    target_lang = session["target_lang"]
    slide_count = session["slide_count"]

    stats = session["processing_stats"]
    text_translated = 0
    text_failed = 0
    images_translated = 0
    images_skipped = 0
    images_failed = 0

    try:
        # Phase A: Translate editable text for all slides (batch per slide)
        for slide_num in range(1, slide_count + 1):
            slide_data = sm.load_slide(session_id, slide_num)

            await emit_event(session_id, "slide_progress", {
                "slide_num": slide_num,
                "stage": "translate_text",
                "status": "started",
                "progress": {"current": slide_num, "total": slide_count},
            })

            # Collect pending paragraphs for batch translation
            pending_indices = []
            pending_texts = []
            for idx, para in enumerate(slide_data["editable_texts"]):
                if para["status"] in ("success", "edited"):
                    text_translated += 1
                elif para["status"] == "pending":
                    pending_indices.append(idx)
                    pending_texts.append(para["original_text"])

            # Batch translate all pending texts in one API call
            if pending_texts:
                translated_batch = await asyncio.to_thread(
                    translate_batch, pending_texts, source_lang, target_lang
                )
                for i, idx in enumerate(pending_indices):
                    para = slide_data["editable_texts"][idx]
                    translated = translated_batch[i]
                    if translated and translated != para["original_text"]:
                        para["translated_text"] = translated
                        para["status"] = "success"
                        text_translated += 1
                    else:
                        para["translated_text"] = translated or para["original_text"]
                        para["status"] = "failed"
                        text_failed += 1

                    await emit_event(session_id, "text_translated", {
                        "slide_num": slide_num,
                        "para_id": para["para_id"],
                        "translated": para["translated_text"],
                        "status": para["status"],
                    })

            slide_data["stage"] = "text_translated"
            sm.save_slide(session_id, slide_num, slide_data)

            await emit_event(session_id, "slide_progress", {
                "slide_num": slide_num,
                "stage": "translate_text",
                "status": "completed",
                "progress": {"current": slide_num, "total": slide_count},
            })

        # Phase B: Process images (OCR + translate + inpaint)
        for slide_num in range(1, slide_count + 1):
            slide_data = sm.load_slide(session_id, slide_num)

            if not slide_data["images"]:
                slide_data["stage"] = "translated"
                sm.save_slide(session_id, slide_num, slide_data)
                continue

            await emit_event(session_id, "slide_progress", {
                "slide_num": slide_num,
                "stage": "process_images",
                "status": "started",
                "progress": {"current": slide_num, "total": slide_count},
            })

            for img_data in slide_data["images"]:
                try:
                    result = await _process_single_image(
                        session_id, session_dir, img_data,
                        source_lang, target_lang
                    )
                    if result == "translated":
                        images_translated += 1
                    elif result == "skipped":
                        images_skipped += 1
                    else:
                        images_failed += 1
                except Exception as e:
                    logger.error(f"Image {img_data['image_id']} failed: {e}")
                    img_data["ocr_status"] = "failed"
                    images_failed += 1

                await emit_event(session_id, "image_processed", {
                    "slide_num": slide_num,
                    "image_id": img_data["image_id"],
                    "region_count": len(img_data.get("regions", [])),
                    "status": img_data.get("ocr_status", "failed"),
                })

            slide_data["stage"] = "translated"
            sm.save_slide(session_id, slide_num, slide_data)

            await emit_event(session_id, "slide_progress", {
                "slide_num": slide_num,
                "stage": "process_images",
                "status": "completed",
                "progress": {"current": slide_num, "total": slide_count},
            })

    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        await emit_event(session_id, "error", {"message": str(e)})

    # Update stats
    stats["text_translated"] = text_translated
    stats["text_failed"] = text_failed
    stats["images_translated"] = images_translated
    stats["images_skipped"] = images_skipped
    stats["images_failed"] = images_failed
    session["processing_status"] = "completed"
    session["processing_stats"] = stats
    sm.save_session(session_id, session)

    await emit_event(session_id, "batch_complete", {
        "text_translated": text_translated,
        "text_failed": text_failed,
        "images_translated": images_translated,
        "images_skipped": images_skipped,
        "images_failed": images_failed,
    })

    # Send sentinel to close SSE streams
    await emit_event(session_id, "done", {})


async def _translate_with_retry(text: str, source: str, target: str,
                                 max_retries: int = 3) -> str:
    """Translate a single text using Google Cloud Translation v3 with retry."""
    for attempt in range(max_retries):
        try:
            result = await asyncio.to_thread(translate_single, text, source, target)
            if result:
                return result
        except Exception as e:
            logger.debug(f"Translation attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)

    logger.warning(f"Translation failed after {max_retries} retries: '{text[:50]}'")
    return text


async def _process_single_image(
    session_id: str, session_dir: Path, img_data: dict,
    source_lang: str, target_lang: str
) -> str:
    """Process a single image: OCR -> translate -> inpaint -> build layers.

    Returns: "translated", "skipped", or "failed".
    """
    img_id = img_data["image_id"]
    orig_path = session_dir / img_data["original_file"]

    if not orig_path.exists():
        logger.warning(f"Original image not found: {orig_path}")
        return "failed"

    image_bytes = orig_path.read_bytes()

    # Check if processable
    from image_utils import is_processable_image, convert_to_png
    if not is_processable_image(img_data.get("content_type", "")):
        img_data["ocr_status"] = "skipped"
        return "skipped"

    # Convert to PNG if needed
    ct = img_data.get("content_type", "image/png")
    if ct != "image/png":
        png_bytes = convert_to_png(image_bytes, ct)
        if png_bytes is None:
            img_data["ocr_status"] = "skipped"
            return "skipped"
        image_bytes = png_bytes

    # Open image
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        img_data["ocr_status"] = "failed"
        return "failed"

    if image.width * image.height < 5000:
        img_data["ocr_status"] = "skipped"
        return "skipped"

    # OCR
    try:
        regions = image_ops.detect_text(image_bytes)
    except Exception as e:
        logger.warning(f"OCR failed for {img_id}: {e}")
        img_data["ocr_status"] = "failed"
        return "failed"

    if not regions:
        img_data["ocr_status"] = "no_text"
        return "skipped"

    # Translate all OCR regions in one batch call
    texts = [r["text"] for r in regions]
    translated = await asyncio.to_thread(translate_batch, texts, source_lang, target_lang)

    # Check if any text changed
    if all(t == o for t, o in zip(translated, texts)):
        img_data["ocr_status"] = "no_change"
        return "skipped"

    # Inpaint
    try:
        inpainted = image_ops.inpaint_sequential(image, regions, mask_mode="precise")
    except Exception as e:
        logger.warning(f"Inpainting failed for {img_id}: {e}")
        img_data["ocr_status"] = "failed"
        return "failed"

    # Save clean image
    clean_path = session_dir / img_data["clean_file"]
    inpainted.save(str(clean_path), "PNG")

    # Build layers with style analysis
    layer_idx = 0
    img_data["regions"] = []
    for region, orig_text, trans_text in zip(regions, texts, translated):
        verts = region["vertices"]
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        x, y = min(xs), min(ys)
        w, h = max(xs) - x, max(ys) - y

        if w <= 0 or h <= 0:
            continue

        # Style analysis
        try:
            style = image_ops.analyze_text_style(image, inpainted, verts)
        except Exception:
            style = {
                "color": (0, 0, 0), "is_bold": False, "is_italic": False,
                "is_underline": False, "font_family": "sans-serif", "_docai_font_size": None,
            }

        # Font sizing
        angle = image_ops._calc_rotation(verts)
        fit_w, fit_h = w, h
        if abs(angle) > 3 and len(verts) >= 4:
            rot_w, rot_h = image_ops._rotated_box_dims(verts)
            fit_w, fit_h = max(rot_w, 10), max(rot_h, 10)

        orig_fs = image_ops._estimate_original_font_size(
            orig_text, fit_h, region.get("word_height", 0),
            docai_font_size=style.get("_docai_font_size"),
        )
        font_size = image_ops._fit_font_size(
            trans_text, target_lang, fit_w, fit_h,
            bold=style["is_bold"], max_size=orig_fs,
        )

        color = style["color"]
        hex_color = "#{:02x}{:02x}{:02x}".format(*color)
        alignment = image_ops._detect_alignment(x, w, image.width)

        layer_id = f"{img_id}_r{layer_idx}"
        img_data["regions"].append({
            "layer_id": layer_id,
            "original_text": orig_text,
            "translated_text": trans_text,
            "status": "success",
            "x": x, "y": y,
            "width": w, "height": h,
            "vertices": [list(v) for v in verts],
            "word_height": region.get("word_height", 0),
            "fontSize": font_size,
            "originalFontSize": orig_fs,
            "fitWidth": fit_w,
            "fitHeight": fit_h,
            "color": hex_color,
            "fontWeight": "bold" if style["is_bold"] else "normal",
            "fontStyle": "italic" if style["is_italic"] else "normal",
            "underline": style["is_underline"],
            "fontFamily": style["font_family"],
            "alignment": alignment,
            "angle": angle,
            "opacity": 1.0,
            "styleSpans": None,
            "user_edited": False,
        })
        layer_idx += 1

    # Normalize font sizes
    if img_data["regions"]:
        _normalize_image_layers(img_data["regions"], target_lang)

    img_data["ocr_status"] = "completed"
    img_data["pixel_width"] = image.width
    img_data["pixel_height"] = image.height
    return "translated"


def _normalize_image_layers(regions: list, target_lang: str):
    """Normalize font sizes for spatially grouped regions."""
    # Convert to the format expected by _normalize_font_sizes
    layers = []
    for r in regions:
        layers.append({
            "x": r["x"], "y": r["y"],
            "width": r["width"], "height": r["height"],
            "fontSize": r["fontSize"],
            "originalFontSize": r["originalFontSize"],
            "fitWidth": r.get("fitWidth", r["width"]),
            "fitHeight": r.get("fitHeight", r["height"]),
            "translatedText": r["translated_text"],
            "bold": r["fontWeight"] == "bold",
            "italic": r["fontStyle"] == "italic",
            "underline": r.get("underline", False),
        })

    try:
        image_ops._normalize_font_sizes(layers, target_lang=target_lang)
    except Exception as e:
        logger.warning(f"Font normalization failed: {e}")
        return

    # Write back normalized values
    for r, l in zip(regions, layers):
        r["fontSize"] = l["fontSize"]
        r["originalFontSize"] = l["originalFontSize"]
