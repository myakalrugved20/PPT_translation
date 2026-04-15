"""Image extraction from PPTX and reinsertion after translation.

Handles Picture shapes, group shapes, SVG detection, and shared images.
"""

import logging
from dataclasses import dataclass
from typing import Iterator

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

logger = logging.getLogger(__name__)


@dataclass
class ExtractedImage:
    slide_index: int
    shape_name: str
    image_bytes: bytes
    content_type: str
    partname: str          # For deduplication
    image_part: object     # ImagePart for blob replacement
    position: tuple        # (left, top, width, height) in EMU


# SVG extension URI used in PPTX
_SVG_EXT_URI = "{96DAC541-7B7A-43D3-8B79-37D633B846F1}"

_NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}


def get_shape_srcrect(shape) -> dict | None:
    """Read PPTX srcRect crop values from a picture shape.

    Returns dict {l, t, r, b} as floats in [0, 1] (fractions of image size),
    or None if no srcRect is set. PPTX stores values as 1/1000 of a percent.
    """
    try:
        sr = shape._element.find(".//a:srcRect", _NS)
        if sr is None:
            return None
        # Empty srcRect element (no attributes) means no crop
        attrs = ["l", "t", "r", "b"]
        if not any(sr.get(a) for a in attrs):
            return None
        return {a: int(sr.get(a, "0")) / 100000.0 for a in attrs}
    except Exception:
        return None


def clear_shape_srcrect(shape):
    """Remove the srcRect element from a picture shape so the full image displays."""
    try:
        for sr in shape._element.findall(".//a:srcRect", _NS):
            sr.getparent().remove(sr)
    except Exception as e:
        logger.warning(f"Failed to clear srcRect on {shape.name}: {e}")


def apply_srcrect_crop(image, srcrect: dict):
    """Crop a PIL image according to a srcRect dict (fractional values).

    srcRect is {l, t, r, b} where each value is the fraction to crop from
    that side.
    """
    w, h = image.size
    left = int(round(w * max(0.0, srcrect.get("l", 0))))
    top = int(round(h * max(0.0, srcrect.get("t", 0))))
    right = w - int(round(w * max(0.0, srcrect.get("r", 0))))
    bottom = h - int(round(h * max(0.0, srcrect.get("b", 0))))
    if left >= right or top >= bottom:
        return image
    return image.crop((left, top, right, bottom))


def _is_svg_only_shape(shape) -> bool:
    """Check if a Picture shape is SVG-only (no raster fallback)."""
    try:
        blip = shape._element.find(
            ".//a:blip", {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        )
        if blip is None:
            return True
        # Check if blip has an embed attribute (raster image)
        embed = blip.get(qn("r:embed"))
        if not embed:
            # No embed = SVG-only, no raster fallback
            return True
        # Also check for SVG extension
        for ext in blip.findall(
            ".//a:ext", {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        ):
            if ext.get("uri") == _SVG_EXT_URI:
                # Has SVG extension but also has raster embed - use the raster
                return False
        return False
    except Exception:
        return False


def _iter_picture_shapes(shapes, slide_index: int) -> Iterator[tuple]:
    """Recursively yield (shape, slide_index) for all Picture shapes."""
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            yield shape, slide_index
        elif shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_picture_shapes(shape.shapes, slide_index)


def extract_images(prs: Presentation) -> list[ExtractedImage]:
    """Extract all images from the presentation, deduplicated by partname.

    Returns list of ExtractedImage objects. Shared images (same partname)
    appear only once - replacing the blob affects all references.
    """
    seen_partnames = set()
    images = []

    for slide_idx, slide in enumerate(prs.slides):
        slide_part = slide.part

        for shape, idx in _iter_picture_shapes(slide.shapes, slide_idx):
            try:
                # Check for SVG-only shapes
                if _is_svg_only_shape(shape):
                    logger.debug(
                        f"Slide {slide_idx + 1}: Skipping SVG-only shape '{shape.name}'"
                    )
                    continue

                # Get the blip element and its embed relationship
                blip = shape._element.find(
                    ".//a:blip",
                    {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"},
                )
                if blip is None:
                    continue

                embed_id = blip.get(qn("r:embed"))
                if not embed_id:
                    continue

                # Resolve the image part
                rel = slide_part.rels[embed_id]
                image_part = rel.target_part
                partname = str(image_part.partname)

                # Deduplicate
                if partname in seen_partnames:
                    logger.debug(
                        f"Slide {slide_idx + 1}: Skipping shared image '{partname}'"
                    )
                    continue
                seen_partnames.add(partname)

                # Extract image data
                image_bytes = image_part.blob
                content_type = image_part.content_type

                position = (
                    shape.left if shape.left is not None else 0,
                    shape.top if shape.top is not None else 0,
                    shape.width if shape.width is not None else 0,
                    shape.height if shape.height is not None else 0,
                )

                images.append(ExtractedImage(
                    slide_index=slide_idx,
                    shape_name=shape.name,
                    image_bytes=image_bytes,
                    content_type=content_type,
                    partname=partname,
                    image_part=image_part,
                    position=position,
                ))

                logger.debug(
                    f"Slide {slide_idx + 1}: Extracted '{shape.name}' "
                    f"({content_type}, {len(image_bytes)} bytes) -> {partname}"
                )

            except Exception as e:
                logger.warning(
                    f"Slide {slide_idx + 1}: Failed to extract image from "
                    f"'{shape.name}': {e}"
                )

    logger.info(f"Extracted {len(images)} unique images from {len(prs.slides)} slides")
    return images


def replace_image(extracted: ExtractedImage, new_png_bytes: bytes):
    """Replace an image in the PPTX with translated PNG bytes.

    Modifies the ImagePart blob directly. Since shared images reference
    the same part, this replacement affects all usages.
    """
    image_part = extracted.image_part
    image_part.blob = new_png_bytes

    # Update content type if it changed (e.g., JPEG -> PNG)
    if image_part.content_type != "image/png":
        image_part._content_type = "image/png"
        logger.debug(
            f"Updated content type: {extracted.content_type} -> image/png "
            f"for {extracted.partname}"
        )
