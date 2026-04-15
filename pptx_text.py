"""Editable text extraction and replacement using python-pptx.

Handles text in shapes, group shapes, table cells, and placeholders.
Preserves run-level formatting during translation.
"""

import logging
import math
import re
import unicodedata
from typing import Callable

from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_AUTO_SIZE

logger = logging.getLogger(__name__)

# Regex to detect Japanese characters (Hiragana, Katakana, CJK Unified Ideographs)
_JP_RE = re.compile(
    r"[\u3040-\u309F"   # Hiragana
    r"\u30A0-\u30FF"    # Katakana
    r"\u4E00-\u9FFF"    # CJK Unified Ideographs
    r"\u3400-\u4DBF"    # CJK Extension A
    r"\uFF00-\uFFEF]"   # Fullwidth Forms
)


def _should_translate(text: str) -> bool:
    """Check if text contains Japanese characters worth translating."""
    stripped = text.strip()
    if not stripped:
        return False
    if len(stripped) < 2:
        return False
    # Must contain at least one Japanese character
    return bool(_JP_RE.search(stripped))


def _iter_shapes(shapes):
    """Recursively yield all shapes including those inside groups."""
    for shape in shapes:
        yield shape
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)


def _collect_paragraphs(prs: Presentation, translate_masters: bool = False):
    """Collect all paragraphs with translatable text from the presentation.

    Returns list of (paragraph, full_text) tuples.
    """
    paragraphs = []

    for slide_idx, slide in enumerate(prs.slides):
        # Shapes on the slide
        for shape in _iter_shapes(slide.shapes):
            _collect_from_shape(shape, paragraphs, slide_idx)

        # Notes slide
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            for para in slide.notes_slide.notes_text_frame.paragraphs:
                text = para.text.strip()
                if _should_translate(text):
                    paragraphs.append((para, text))

    if translate_masters:
        for master in prs.slide_masters:
            for shape in _iter_shapes(master.shapes):
                _collect_from_shape(shape, paragraphs, -1)
            for layout in master.slide_layouts:
                for shape in _iter_shapes(layout.shapes):
                    _collect_from_shape(shape, paragraphs, -1)

    return paragraphs


def _collect_from_shape(shape, paragraphs, slide_idx):
    """Extract paragraphs from a single shape (text frame or table)."""
    # Text frame
    if shape.has_text_frame:
        for para in shape.text_frame.paragraphs:
            text = para.text.strip()
            if _should_translate(text):
                paragraphs.append((para, text))

    # Table
    if shape.has_table:
        for row in shape.table.rows:
            for cell in row.cells:
                for para in cell.text_frame.paragraphs:
                    text = para.text.strip()
                    if _should_translate(text):
                        paragraphs.append((para, text))


def _replace_paragraph_text(para, new_text: str):
    """Replace paragraph text while preserving formatting of the first run.

    Strategy: put all translated text in the first run, clear remaining runs.
    This preserves the first run's font, size, color, bold/italic settings.
    """
    runs = para.runs
    if not runs:
        # No runs (might be a field or placeholder) - try direct XML manipulation
        # Clear existing text elements and add the new text
        from lxml import etree
        nsmap = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        # Remove all <a:r> elements
        for r_elem in para._p.findall(".//a:r", nsmap):
            para._p.remove(r_elem)
        # Add a new run with the text
        r_elem = etree.SubElement(para._p, f"{{{nsmap['a']}}}r")
        t_elem = etree.SubElement(r_elem, f"{{{nsmap['a']}}}t")
        t_elem.text = new_text
        return

    # Put all text in the first run
    runs[0].text = new_text

    # Clear remaining runs
    for run in runs[1:]:
        run.text = ""


def extract_and_translate_text(
    prs: Presentation,
    source_lang: str,
    target_lang: str,
    translate_fn: Callable[[list[str], str, str], list[str]],
    translate_masters: bool = False,
) -> dict:
    """Walk all slides, extract paragraph text, batch translate, and replace in-place.

    Args:
        prs: python-pptx Presentation object (modified in-place)
        source_lang: source language code
        target_lang: target language code
        translate_fn: function(texts, source, target) -> translated_texts
        translate_masters: whether to translate slide master text

    Returns:
        Stats dict with counts.
    """
    logger.info("Collecting editable text paragraphs...")
    paragraphs = _collect_paragraphs(prs, translate_masters)
    logger.info(f"Found {len(paragraphs)} paragraphs with Japanese text")

    if not paragraphs:
        return {"paragraphs_translated": 0}

    # Batch translate all texts
    texts = [text for _, text in paragraphs]
    logger.info(f"Translating {len(texts)} text segments...")
    translated = translate_fn(texts, source_lang, target_lang)

    # Replace text in-place
    replaced = 0
    for (para, original), new_text in zip(paragraphs, translated):
        if new_text and new_text != original:
            _replace_paragraph_text(para, new_text)
            replaced += 1
            logger.debug(f"Replaced: '{original[:50]}' -> '{new_text[:50]}'")

    logger.info(f"Replaced text in {replaced}/{len(paragraphs)} paragraphs")
    return {"paragraphs_translated": replaced, "paragraphs_total": len(paragraphs)}


# ── Auto-fit text within shape bounds ───────────────────────────────────

# Average character width as a ratio of font size (empirical: ~0.55 for Latin)
_AVG_CHAR_WIDTH_RATIO = 0.55
_LINE_HEIGHT_RATIO = 1.2
_MIN_FONT_PT = 6


def auto_fit_text_in_shape(shape):
    """Auto-shrink font sizes in a shape so text fits within shape bounds.

    Adjusts all runs in all paragraphs of the shape's text frame.
    Uses heuristic text measurement (no rendering engine needed).
    """
    if not shape.has_text_frame:
        return
    if shape.width is None or shape.height is None:
        return

    tf = shape.text_frame
    full_text = tf.text.strip()
    if not full_text:
        return

    # Enable word wrap
    tf.word_wrap = True

    # Get shape dimensions in points (1 inch = 72 pt, 1 inch = 914400 EMU)
    shape_w_pt = shape.width / 914400 * 72
    shape_h_pt = shape.height / 914400 * 72

    # Account for internal margins (python-pptx default ~0.05 inch each side)
    margin_pt = 7.2  # ~0.1 inch total horizontal margin
    usable_w = shape_w_pt - margin_pt
    usable_h = shape_h_pt - margin_pt

    if usable_w <= 0 or usable_h <= 0:
        return

    # Collect all font sizes across all runs (handle inherited/None sizes)
    original_sizes = []
    for para in tf.paragraphs:
        for run in para.runs:
            if run.font.size:
                original_sizes.append(run.font.size.pt)

    # If no explicit sizes, estimate from shape height and paragraph count
    if not original_sizes:
        # Guess: inherited size is typically shape_height / (line_count * 1.5)
        line_count = max(1, len(tf.paragraphs))
        estimated = min(24, usable_h / (line_count * _LINE_HEIGHT_RATIO))
        estimated = max(8, estimated)
        original_sizes = [estimated]

    max_font_size = max(original_sizes)

    # Check if text fits at current size
    if _text_fits(full_text, max_font_size, usable_w, usable_h, len(tf.paragraphs)):
        return  # Already fits, no adjustment needed

    # Binary search for the largest font size that fits
    lo = _MIN_FONT_PT
    hi = max_font_size
    best = lo

    while lo <= hi:
        mid = (lo + hi) / 2
        if _text_fits(full_text, mid, usable_w, usable_h, len(tf.paragraphs)):
            best = mid
            lo = mid + 0.5
        else:
            hi = mid - 0.5

    # Apply fitted size to all runs (set explicitly even if previously inherited)
    scale = best / max_font_size if max_font_size > 0 else 1
    for para in tf.paragraphs:
        for run in para.runs:
            if run.font.size:
                new_size = max(_MIN_FONT_PT, run.font.size.pt * scale)
                run.font.size = Pt(new_size)
            else:
                run.font.size = Pt(best)

    logger.debug(
        f"Auto-fit: {max_font_size:.1f}pt -> {best:.1f}pt "
        f"(scale {scale:.2f}) for '{full_text[:40]}'"
    )


def _text_fits(text: str, font_size_pt: float, box_w_pt: float, box_h_pt: float,
               para_count: int) -> bool:
    """Heuristic check: does text at given font size fit in the box?"""
    if font_size_pt <= 0:
        return True

    char_w = font_size_pt * _AVG_CHAR_WIDTH_RATIO
    line_h = font_size_pt * _LINE_HEIGHT_RATIO
    chars_per_line = max(1, int(box_w_pt / char_w))

    # Estimate total lines needed
    total_lines = 0
    for para_text in text.split("\n"):
        para_text = para_text.strip()
        if not para_text:
            total_lines += 1
            continue
        lines_needed = math.ceil(len(para_text) / chars_per_line)
        total_lines += max(1, lines_needed)

    # Add extra lines for paragraph spacing
    total_lines += max(0, para_count - 1) * 0.3

    total_h = total_lines * line_h
    return total_h <= box_h_pt
