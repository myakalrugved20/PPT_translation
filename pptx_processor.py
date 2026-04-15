"""PPTX parsing, thumbnail generation, and export builder."""

import io
import logging
import re
import subprocess
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

from pptx_text import _should_translate, _iter_shapes, _replace_paragraph_text, auto_fit_text_in_shape
from pptx_images import (
    extract_images, replace_image, ExtractedImage,
    get_shape_srcrect, clear_shape_srcrect, apply_srcrect_crop,
)
import image_ops
from image_utils import convert_to_png, is_processable_image
import session_manager as sm

logger = logging.getLogger(__name__)

# EMU per inch and pixels per inch for conversion
EMU_PER_INCH = 914400
DEFAULT_DPI = 96
THUMB_WIDTH = 960  # thumbnail width in pixels


def parse_and_setup_session(session_id: str, pptx_path: Path) -> dict:
    """Parse PPTX, extract texts/images per slide, generate thumbnails.

    Returns updated session state.
    """
    session_dir = sm.get_session_dir(session_id)
    session = sm.load_session(session_id)

    # Copy PPTX to session
    dest = session_dir / "original.pptx"
    shutil.copy2(str(pptx_path), str(dest))

    prs = Presentation(str(dest))
    slide_count = len(prs.slides)
    session["slide_count"] = slide_count

    # Get slide dimensions
    slide_w_emu = prs.slide_width
    slide_h_emu = prs.slide_height
    slide_w_px = int(slide_w_emu / EMU_PER_INCH * DEFAULT_DPI)
    slide_h_px = int(slide_h_emu / EMU_PER_INCH * DEFAULT_DPI)

    # Extract all images from PPTX (deduplicated)
    all_images = extract_images(prs)
    image_map = {}  # partname -> ExtractedImage
    for img in all_images:
        image_map[img.partname] = img
        # Save original image to session
        img_id = _partname_to_id(img.partname)
        img_path = session_dir / "images" / f"{img_id}_original.png"
        # Convert to PNG if needed
        if img.content_type == "image/png":
            img_path.write_bytes(img.image_bytes)
        else:
            png_bytes = convert_to_png(img.image_bytes, img.content_type)
            if png_bytes:
                img_path.write_bytes(png_bytes)
            else:
                # Save raw bytes as fallback
                ext = img.content_type.split("/")[-1]
                img_path = session_dir / "images" / f"{img_id}_original.{ext}"
                img_path.write_bytes(img.image_bytes)

    total_paragraphs = 0

    # Process each slide
    for slide_idx, slide in enumerate(prs.slides):
        slide_num = slide_idx + 1
        slide_data = {
            "slide_num": slide_num,
            "stage": "uploaded",
            "slide_dimensions_emu": {
                "width": slide_w_emu,
                "height": slide_h_emu,
            },
            "editable_texts": [],
            "images": [],
        }

        # Collect editable text paragraphs
        para_idx = 0
        for shape in _iter_shapes(slide.shapes):
            if shape.has_text_frame:
                shape_bounds = {
                    "left": shape.left or 0,
                    "top": shape.top or 0,
                    "width": shape.width or 0,
                    "height": shape.height or 0,
                }
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if _should_translate(text):
                        # Get formatting from first run
                        formatting = _get_formatting(para)
                        shape_name = shape.name or f"Shape {shape.shape_id}"
                        slide_data["editable_texts"].append({
                            "para_id": f"s{slide_num}_p{para_idx}",
                            "original_text": text,
                            "translated_text": "",
                            "status": "pending",
                            "shape_name": shape_name,
                            "shape_bounds_emu": shape_bounds,
                            "formatting": formatting,
                            "user_edited": False,
                        })
                        para_idx += 1
                        total_paragraphs += 1

            if shape.has_table:
                table_bounds = {
                    "left": shape.left or 0,
                    "top": shape.top or 0,
                    "width": shape.width or 0,
                    "height": shape.height or 0,
                }
                for row in shape.table.rows:
                    for cell in row.cells:
                        for para in cell.text_frame.paragraphs:
                            text = para.text.strip()
                            if _should_translate(text):
                                formatting = _get_formatting(para)
                                slide_data["editable_texts"].append({
                                    "para_id": f"s{slide_num}_p{para_idx}",
                                    "original_text": text,
                                    "translated_text": "",
                                    "status": "pending",
                                    "shape_name": f"Table Cell",
                                    "shape_bounds_emu": table_bounds,
                                    "formatting": formatting,
                                    "user_edited": False,
                                })
                                para_idx += 1
                                total_paragraphs += 1

        # Collect images for this slide
        slide_part = slide.part
        seen_on_slide = set()
        shape_seq = 0
        for shape in _iter_picture_shapes_flat(slide.shapes):
            try:
                blip = shape._element.find(
                    ".//a:blip",
                    {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"},
                )
                if blip is None:
                    continue
                embed_id = blip.get(qn("r:embed"))
                if not embed_id:
                    continue

                rel = slide_part.rels[embed_id]
                partname = str(rel.target_part.partname)

                if partname not in image_map:
                    continue

                # Check for srcRect cropping on this shape
                srcrect = get_shape_srcrect(shape)

                # Build image_id: shape-specific if cropped, partname-based otherwise
                base_id = _partname_to_id(partname)
                if srcrect:
                    img_id = f"{base_id}_s{slide_num}_{shape_seq}"
                else:
                    if partname in seen_on_slide:
                        shape_seq += 1
                        continue
                    img_id = base_id
                seen_on_slide.add(partname)
                shape_seq += 1

                ext_img = image_map[partname]
                orig_path = session_dir / "images" / f"{img_id}_original.png"

                # If this is a cropped variant, generate the cropped PNG now
                if srcrect and not orig_path.exists():
                    try:
                        full_img = Image.open(io.BytesIO(ext_img.image_bytes)).convert("RGB")
                        cropped = apply_srcrect_crop(full_img, srcrect)
                        cropped.save(str(orig_path), "PNG")
                    except Exception as e:
                        logger.warning(f"Failed to crop image {img_id}: {e}")

                # Get image dimensions
                px_w, px_h = 0, 0
                if orig_path.exists():
                    try:
                        with Image.open(orig_path) as im:
                            px_w, px_h = im.size
                    except Exception:
                        pass

                slide_data["images"].append({
                    "image_id": img_id,
                    "partname": partname,
                    "content_type": ext_img.content_type,
                    "original_file": f"images/{img_id}_original.png",
                    "clean_file": f"images/{img_id}_clean.png",
                    "pixel_width": px_w,
                    "pixel_height": px_h,
                    "shape_name": shape.name or "Picture",
                    "shape_idx": shape_seq - 1,  # position in slide for export lookup
                    "srcrect": srcrect,           # original PPTX crop (l,t,r,b fractions)
                    "position_emu": {
                        "left": shape.left or 0,
                        "top": shape.top or 0,
                        "width": shape.width or 0,
                        "height": shape.height or 0,
                    },
                    "ocr_status": "pending",
                    "regions": [],
                })
            except Exception as e:
                logger.warning(f"Slide {slide_num}: Error processing image shape: {e}")

        sm.save_slide(session_id, slide_num, slide_data)

    # Generate thumbnails
    _generate_thumbnails(session_id, session_dir, prs, slide_w_px, slide_h_px)

    session["processing_stats"]["text_paragraphs_total"] = total_paragraphs
    session["processing_stats"]["images_total"] = len(all_images)
    sm.save_session(session_id, session)

    logger.info(
        f"Session {session_id}: {slide_count} slides, "
        f"{total_paragraphs} text paragraphs, {len(all_images)} images"
    )
    return session


def _iter_picture_shapes_flat(shapes):
    """Recursively yield Picture shapes."""
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            yield shape
        elif shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_picture_shapes_flat(shape.shapes)


def _partname_to_id(partname: str) -> str:
    """Convert /ppt/media/image12.png -> img_012"""
    name = Path(partname).stem  # "image12"
    num = re.search(r"(\d+)", name)
    if num:
        return f"img_{int(num.group(1)):03d}"
    return f"img_{hash(partname) % 10000:04d}"


def _get_formatting(para) -> dict:
    """Extract formatting info from paragraph's first run."""
    fmt = {
        "font_name": None,
        "font_size_pt": None,
        "bold": False,
        "italic": False,
        "color_hex": None,
    }
    if para.runs:
        run = para.runs[0]
        font = run.font
        fmt["font_name"] = font.name
        if font.size:
            fmt["font_size_pt"] = round(font.size.pt, 1)
        fmt["bold"] = bool(font.bold)
        fmt["italic"] = bool(font.italic)
        try:
            if font.color and font.color.type is not None:
                fmt["color_hex"] = f"#{font.color.rgb}"
        except (AttributeError, TypeError):
            pass
    return fmt


def _generate_thumbnails(session_id: str, session_dir: Path, prs, slide_w: int, slide_h: int):
    """Generate slide thumbnails.

    Order of preference:
    1. PowerPoint COM (Windows, pixel-perfect, renders all layout/master shapes)
    2. LibreOffice headless (cross-platform, may drop layout/master pictures)
    3. Pillow-based fallback (basic rendering only)
    """
    # Try PowerPoint COM first (best fidelity on Windows)
    try:
        _generate_thumbnails_powerpoint(session_dir)
        return
    except Exception as e:
        logger.warning(f"PowerPoint COM thumbnail generation failed: {e}")

    # Try LibreOffice (check PATH, then known install locations)
    soffice = shutil.which("soffice")
    if not soffice:
        for candidate in [
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        ]:
            if Path(candidate).exists():
                soffice = candidate
                break
    if soffice:
        try:
            _generate_thumbnails_libreoffice(session_dir, soffice)
            return
        except Exception as e:
            logger.warning(f"LibreOffice thumbnail generation failed: {e}")

    # Fallback: Pillow-based thumbnails
    _generate_thumbnails_pillow(session_id, session_dir, prs, slide_w, slide_h)


def _generate_thumbnails_powerpoint(session_dir: Path):
    """Generate thumbnails using PowerPoint via COM automation.

    Pixel-perfect rendering of all slide content including layout/master pictures
    and theme backgrounds. Requires Microsoft PowerPoint installed on Windows.
    """
    import comtypes.client
    import pythoncom

    pptx_path = session_dir / "original.pptx"
    slides_dir = session_dir / "slides"
    if not pptx_path.exists():
        raise FileNotFoundError(f"PPTX not found: {pptx_path}")

    # PowerPoint requires absolute paths
    abs_pptx = str(pptx_path.resolve())
    abs_slides = str(slides_dir.resolve())

    pythoncom.CoInitialize()
    powerpoint = None
    presentation = None
    try:
        powerpoint = comtypes.client.CreateObject("PowerPoint.Application")
        # Don't try to set Visible=False (raises error on some PowerPoint versions)

        # Open the presentation (read-only, no window, no recent files)
        presentation = powerpoint.Presentations.Open(
            abs_pptx,
            ReadOnly=True,
            Untitled=False,
            WithWindow=False,
        )

        # Export each slide to PNG
        # PowerPoint slide dimensions are in points (1 pt = 1/72 inch)
        slide_w_pt = presentation.PageSetup.SlideWidth
        slide_h_pt = presentation.PageSetup.SlideHeight
        # Render at THUMB_WIDTH pixel width
        scale = THUMB_WIDTH / slide_w_pt
        out_w = int(THUMB_WIDTH)
        out_h = int(round(slide_h_pt * scale))

        for slide in presentation.Slides:
            num = slide.SlideIndex
            out_path = slides_dir / f"slide_{num:03d}_thumb.png"
            slide.Export(str(out_path.resolve()), "PNG", out_w, out_h)

        logger.info(
            f"PowerPoint COM generated {presentation.Slides.Count} thumbnails "
            f"at {out_w}x{out_h}"
        )
    finally:
        try:
            if presentation is not None:
                presentation.Close()
        except Exception:
            pass
        try:
            if powerpoint is not None:
                powerpoint.Quit()
        except Exception:
            pass
        pythoncom.CoUninitialize()


def _generate_thumbnails_libreoffice(session_dir: Path, soffice: str):
    """Generate thumbnails using LibreOffice headless (PDF -> PNG per page).

    LibreOffice --convert-to png only exports the first slide,
    so we export to PDF first, then convert each page to PNG via pdf2image.
    """
    slides_dir = session_dir / "slides"
    pptx_path = session_dir / "original.pptx"

    # Step 1: Convert PPTX to PDF (all slides)
    pdf_path = session_dir / "slides_export.pdf"
    result = subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf",
         "--outdir", str(session_dir), str(pptx_path)],
        capture_output=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"soffice PDF export failed: {result.stderr.decode()}")

    # LibreOffice names the output based on input filename
    generated_pdf = session_dir / (pptx_path.stem + ".pdf")
    if generated_pdf.exists() and generated_pdf != pdf_path:
        generated_pdf.rename(pdf_path)

    if not pdf_path.exists():
        raise RuntimeError("PDF file not generated by LibreOffice")

    # Step 2: Convert each PDF page to PNG
    from pdf2image import convert_from_path
    images = convert_from_path(str(pdf_path), dpi=150)
    logger.info(f"LibreOffice generated {len(images)} slide thumbnails")

    for i, img in enumerate(images):
        slide_num = i + 1
        # Resize to thumbnail width
        if img.width > THUMB_WIDTH:
            ratio = THUMB_WIDTH / img.width
            new_h = int(img.height * ratio)
            img = img.resize((THUMB_WIDTH, new_h), Image.LANCZOS)
        dest = slides_dir / f"slide_{slide_num:03d}_thumb.png"
        img.save(str(dest), "PNG")

    # Cleanup PDF
    try:
        pdf_path.unlink()
    except Exception:
        pass


def _get_cjk_font(size: int) -> ImageFont.FreeTypeFont:
    """Load the Noto Sans CJK font at the given size."""
    cjk_path = Path(__file__).resolve().parent / "fonts" / "NotoSansCJKsc-Regular.otf"
    if cjk_path.exists():
        return ImageFont.truetype(str(cjk_path), size)
    # Fallback to any available font
    for name in ["msgothic.ttc", "msmincho.ttc", "meiryo.ttc", "arial.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _get_slide_bg_color(slide) -> tuple:
    """Try to extract background color from slide or its layout."""
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
          "p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
    # Check slide background, then layout background
    for elem in [slide._element, slide.slide_layout._element]:
        try:
            bg = elem.find(".//p:bg", ns)
            if bg is not None:
                solid = bg.find(".//a:solidFill/a:srgbClr", ns)
                if solid is not None:
                    val = solid.get("val")
                    if val:
                        return (int(val[0:2], 16), int(val[2:4], 16), int(val[4:6], 16))
        except Exception:
            pass
    return (255, 255, 255)


def _get_text_color(para) -> tuple:
    """Get text color from paragraph's first run, fallback to dark gray."""
    try:
        if para.runs:
            font = para.runs[0].font
            if font.color and font.color.type is not None:
                rgb = font.color.rgb
                return (rgb[0], rgb[1], rgb[2]) if hasattr(rgb, '__getitem__') else (51, 51, 51)
    except Exception:
        pass
    return (51, 51, 51)


def _wrap_text_pillow(text: str, font, max_width: int) -> list:
    """Simple word/character wrapping for Pillow text rendering."""
    if max_width <= 0:
        return [text]
    lines = []
    current = ""
    for ch in text:
        test = current + ch
        bbox = font.getbbox(test)
        w = bbox[2] - bbox[0] if bbox else 0
        if w > max_width and current:
            lines.append(current)
            current = ch
        else:
            current = test
    if current:
        lines.append(current)
    return lines if lines else [text]


def _generate_thumbnails_pillow(session_id: str, session_dir: Path, prs, slide_w: int, slide_h: int):
    """Generate thumbnails using Pillow with CJK font support.

    Renders: background color + images at positions + text with Japanese font.
    """
    if slide_w <= 0:
        slide_w = 960
    if slide_h <= 0:
        slide_h = 540
    scale = THUMB_WIDTH / slide_w
    thumb_h = int(slide_h * scale)

    for slide_idx, slide in enumerate(prs.slides):
        slide_num = slide_idx + 1

        # Background color from slide/layout
        bg_color = _get_slide_bg_color(slide)
        thumb = Image.new("RGB", (THUMB_WIDTH, thumb_h), bg_color)
        draw = ImageDraw.Draw(thumb)

        # Composite images at their positions
        for shape in _iter_picture_shapes_flat(slide.shapes):
            try:
                blip = shape._element.find(
                    ".//a:blip",
                    {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"},
                )
                if blip is None:
                    continue
                embed_id = blip.get(qn("r:embed"))
                if not embed_id:
                    continue
                rel = slide.part.rels[embed_id]
                image_bytes = rel.target_part.blob

                img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

                left = int((shape.left or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)
                top = int((shape.top or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)
                width = int((shape.width or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)
                height = int((shape.height or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)

                if width > 0 and height > 0:
                    img = img.resize((width, height), Image.LANCZOS)
                    thumb.paste(img, (left, top), img if img.mode == "RGBA" else None)
            except Exception:
                pass

        # Render text with CJK font
        for shape in _iter_shapes(slide.shapes):
            if shape.has_text_frame and shape.text.strip():
                try:
                    left = int((shape.left or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)
                    top = int((shape.top or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)
                    width = int((shape.width or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)
                    height = int((shape.height or 0) / EMU_PER_INCH * DEFAULT_DPI * scale)
                    if width < 10 or height < 10:
                        continue

                    # Render each paragraph
                    y_cursor = top + 2
                    for para in shape.text_frame.paragraphs:
                        text = para.text.strip()
                        if not text:
                            y_cursor += 4
                            continue

                        # Estimate font size from paragraph formatting
                        font_size = max(8, min(20, height // max(1, len(shape.text_frame.paragraphs))))
                        if para.runs and para.runs[0].font.size:
                            font_size = min(24, max(8, int(para.runs[0].font.size.pt * scale * 0.9)))
                        font = _get_cjk_font(font_size)
                        color = _get_text_color(para)

                        # Word wrap within shape width
                        lines = _wrap_text_pillow(text, font, width - 4)
                        for line in lines:
                            if y_cursor + font_size > top + height:
                                break
                            draw.text((left + 2, y_cursor), line, fill=color, font=font)
                            y_cursor += font_size + 2
                except Exception:
                    pass

        # Slide number badge
        badge_font = _get_cjk_font(11)
        badge_text = str(slide_num)
        draw.rounded_rectangle(
            [(THUMB_WIDTH - 30, thumb_h - 22), (THUMB_WIDTH - 5, thumb_h - 4)],
            radius=3, fill=(0, 0, 0, 180),
        )
        draw.text((THUMB_WIDTH - 25, thumb_h - 20), badge_text, fill=(255, 255, 255), font=badge_font)

        thumb_path = session_dir / "slides" / f"slide_{slide_num:03d}_thumb.png"
        thumb.save(str(thumb_path), "PNG")

    logger.info(f"Generated {len(prs.slides)} Pillow-based thumbnails")


def build_export_pptx(session_id: str) -> Path:
    """Build the final translated PPTX from session state.

    Returns:
        Path to the output PPTX file.
    """
    session_dir = sm.get_session_dir(session_id)
    session = sm.load_session(session_id)
    output_path = session_dir / "output.pptx"

    prs = Presentation(str(session_dir / "original.pptx"))

    # Phase 1: Apply editable text translations
    for slide_num in range(1, session["slide_count"] + 1):
        slide_data = sm.load_slide(session_id, slide_num)
        slide = prs.slides[slide_num - 1]

        # Build mapping of translated texts
        translations = {}
        for para_info in slide_data["editable_texts"]:
            if para_info["status"] in ("success", "edited") and para_info["translated_text"]:
                translations[para_info["original_text"]] = para_info["translated_text"]

        # Apply to slide shapes
        _apply_text_to_slide(slide, translations)

    # Phase 2: Apply image translations
    # Build partname -> image_part mapping
    image_parts = {}
    all_images = extract_images(prs)
    for img in all_images:
        image_parts[img.partname] = img

    for slide_num in range(1, session["slide_count"] + 1):
        slide_data = sm.load_slide(session_id, slide_num)
        for img_data in slide_data["images"]:
            if not img_data["regions"]:
                continue

            partname = img_data["partname"]
            if partname not in image_parts:
                continue

            clean_path = session_dir / img_data["clean_file"]
            if not clean_path.exists():
                logger.warning(f"Clean image not found: {clean_path}")
                continue

            try:
                clean_image = Image.open(str(clean_path)).convert("RGB")
                layers = _build_export_layers(img_data["regions"])

                if layers:
                    rendered = image_ops.render_layers_on_image(
                        clean_image, layers, session["target_lang"]
                    )

                    # Restore original image dimensions if LaMa padding changed them.
                    # PowerPoint shapes use the original image's pixel dimensions for
                    # srcRect cropping; mismatched dimensions cause the new image
                    # to be cropped or stretched in the slide.
                    orig_path = session_dir / img_data["original_file"]
                    if orig_path.exists():
                        try:
                            with Image.open(str(orig_path)) as orig_im:
                                orig_w, orig_h = orig_im.size
                            if rendered.size != (orig_w, orig_h):
                                logger.debug(
                                    f"Resizing rendered image from {rendered.size} "
                                    f"to original {(orig_w, orig_h)} for {partname}"
                                )
                                rendered = rendered.resize((orig_w, orig_h), Image.LANCZOS)
                        except Exception as e:
                            logger.warning(f"Could not check original size for {partname}: {e}")

                    buf = io.BytesIO()
                    rendered.save(buf, format="PNG")
                    replace_image(image_parts[partname], buf.getvalue())
            except Exception as e:
                logger.error(f"Failed to render image {partname}: {e}")

    # Phase 3: Apply geometry updates (from the Overview editor)
    for slide_num in range(1, session["slide_count"] + 1):
        slide_data = sm.load_slide(session_id, slide_num)
        slide = prs.slides[slide_num - 1]
        _apply_geometry_to_slide(slide, slide_num, slide_data)

    prs.save(str(output_path))
    session["export_ready"] = True
    sm.save_session(session_id, session)

    logger.info(f"Exported PPTX to {output_path}")
    return output_path


def _apply_geometry_to_slide(slide, slide_num: int, slide_data: dict):
    """Write shape_bounds_emu / position_emu back to shapes if the user moved them."""
    # Text shapes — iterate in the same order as parse (`_iter_shapes`).
    # editable_texts entries are flattened per-paragraph with a shared shape_bounds_emu
    # per shape, so we only need to apply bounds once per shape.
    text_entries = {e["para_id"]: e for e in slide_data.get("editable_texts", [])}
    para_idx = 0
    for shape in _iter_shapes(slide.shapes):
        applied = False
        if shape.has_text_frame:
            for para in shape.text_frame.paragraphs:
                text = para.text.strip()
                if _should_translate(text):
                    entry = text_entries.get(f"s{slide_num}_p{para_idx}")
                    if entry and not applied:
                        _apply_shape_bounds(shape, entry.get("shape_bounds_emu"))
                        applied = True
                    para_idx += 1
        if shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    for para in cell.text_frame.paragraphs:
                        text = para.text.strip()
                        if _should_translate(text):
                            entry = text_entries.get(f"s{slide_num}_p{para_idx}")
                            if entry and not applied:
                                _apply_shape_bounds(shape, entry.get("shape_bounds_emu"))
                                applied = True
                            para_idx += 1

    # Picture shapes — reconstruct image_id in the same way parse did.
    img_entries = {e["image_id"]: e for e in slide_data.get("images", [])}
    seen_on_slide: set = set()
    shape_seq = 0
    for shape in _iter_picture_shapes_flat(slide.shapes):
        try:
            blip = shape._element.find(
                ".//a:blip",
                {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"},
            )
            if blip is None:
                continue
            embed_id = blip.get(qn("r:embed"))
            if not embed_id:
                continue
            rel = slide.part.rels[embed_id]
            partname = str(rel.target_part.partname)

            srcrect = get_shape_srcrect(shape)
            base_id = _partname_to_id(partname)
            if srcrect:
                img_id = f"{base_id}_s{slide_num}_{shape_seq}"
            else:
                if partname in seen_on_slide:
                    shape_seq += 1
                    continue
                img_id = base_id
            seen_on_slide.add(partname)
            shape_seq += 1

            entry = img_entries.get(img_id)
            if entry:
                _apply_shape_bounds(shape, entry.get("position_emu"))
        except Exception as e:
            logger.warning(f"Slide {slide_num}: geometry apply skipped for picture: {e}")


def _apply_shape_bounds(shape, bounds: dict | None):
    """Set shape.left/top/width/height from an EMU dict, skipping no-op writes."""
    if not bounds:
        return
    try:
        for attr, key in (("left", "left"), ("top", "top"),
                          ("width", "width"), ("height", "height")):
            new_val = bounds.get(key)
            if new_val is None:
                continue
            cur = getattr(shape, attr) or 0
            if abs(int(new_val) - int(cur)) > 1:
                setattr(shape, attr, Emu(int(new_val)))
    except Exception as e:
        logger.warning(f"Failed to apply shape bounds: {e}")


def _apply_text_to_slide(slide, translations: dict):
    """Apply text translations to a slide's shapes, auto-fitting text to bounds."""
    for shape in _iter_shapes(slide.shapes):
        if shape.has_text_frame:
            modified = False
            for para in shape.text_frame.paragraphs:
                text = para.text.strip()
                if text in translations:
                    _replace_paragraph_text(para, translations[text])
                    modified = True
            if modified:
                auto_fit_text_in_shape(shape)

        if shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    for para in cell.text_frame.paragraphs:
                        text = para.text.strip()
                        if text in translations:
                            _replace_paragraph_text(para, translations[text])


def _build_export_layers(regions: list) -> list:
    """Convert session region data to render layer format."""
    layers = []
    for r in regions:
        if r["status"] not in ("success", "edited") or not r.get("translated_text"):
            continue
        layers.append({
            "text": r["translated_text"],
            "x": r["x"],
            "y": r["y"],
            "width": r["width"],
            "height": r["height"],
            "fontSize": r.get("fontSize", 14),
            "originalFontSize": r.get("originalFontSize", 16),
            "color": r.get("color", "#000000"),
            "fontWeight": r.get("fontWeight", "normal"),
            "fontStyle": r.get("fontStyle", "normal"),
            "underline": r.get("underline", False),
            "fontFamily": r.get("fontFamily", "sans-serif"),
            "alignment": r.get("alignment", "center"),
            "angle": r.get("angle", 0.0),
            "opacity": r.get("opacity", 1.0),
            "styleSpans": r.get("styleSpans"),
        })
    return layers
