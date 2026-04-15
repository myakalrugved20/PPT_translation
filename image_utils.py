"""Image format conversion utilities (WDP/WMF/EMF/GIF -> PNG)."""

import io
import logging
from PIL import Image

logger = logging.getLogger(__name__)


def convert_to_png(image_bytes: bytes, content_type: str) -> bytes | None:
    """Convert image bytes to PNG format for OCR processing.

    Returns PNG bytes, or None if conversion fails.
    """
    ct = content_type.lower()

    # Formats Pillow handles directly
    if ct in ("image/png", "image/jpeg", "image/gif", "image/bmp", "image/tiff"):
        try:
            img = Image.open(io.BytesIO(image_bytes))
            # For GIF, take first frame
            if hasattr(img, "n_frames") and img.n_frames > 1:
                img.seek(0)
            img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as e:
            logger.warning(f"Pillow conversion failed for {ct}: {e}")
            return None

    # SVG - skip (icons without text in this PPTX)
    if ct in ("image/svg+xml",):
        logger.info("Skipping SVG image (no text expected)")
        return None

    # WDP / JPEG XR (HD Photo)
    if ct in ("image/vnd.ms-photo", "image/jxr", "image/wdp"):
        return _convert_wdp(image_bytes)

    # WMF / EMF - typically tiny icons, skip with warning
    if ct in ("image/x-wmf", "image/x-emf", "image/wmf", "image/emf"):
        logger.warning(f"Skipping {ct} image (vector metafile, likely icon)")
        return None

    # Unknown format - try Pillow as last resort
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception as e:
        logger.warning(f"Cannot convert unknown format {ct}: {e}")
        return None


def _convert_wdp(image_bytes: bytes) -> bytes | None:
    """Convert WDP (JPEG XR / HD Photo) to PNG."""
    # Try imagecodecs first
    try:
        import imagecodecs
        import numpy as np
        arr = imagecodecs.jpegxr_decode(image_bytes)
        img = Image.fromarray(arr).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        logger.debug("imagecodecs not available for WDP conversion")
    except Exception as e:
        logger.debug(f"imagecodecs WDP decode failed: {e}")

    # Try pillow-jxl
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception as e:
        logger.debug(f"Pillow WDP decode failed: {e}")

    logger.warning("Cannot convert WDP image (install imagecodecs for JPEG XR support)")
    return None


def is_processable_image(content_type: str) -> bool:
    """Check if image type is worth attempting OCR on."""
    ct = content_type.lower()
    # Skip SVGs, WMF, EMF (vector formats unlikely to have raster text)
    skip = {"image/svg+xml", "image/x-wmf", "image/x-emf", "image/wmf", "image/emf"}
    return ct not in skip
