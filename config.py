"""Configuration management, logging setup, and CLI argument parsing."""

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TranslationConfig:
    input_pptx: Path
    output_pptx: Path = None
    source_lang: str = "ja"
    target_lang: str = "en"

    # Processing flags
    translate_text: bool = True
    translate_images: bool = True
    translate_masters: bool = False
    use_docai: bool = False
    verbose: bool = False

    # Image processing
    min_image_area: int = 5000  # Skip images smaller than this (pixels)
    skip_svg: bool = True
    inpaint_mask_mode: str = "precise"  # "precise" or "fill"

    # Paths
    font_dir: Path = Path(__file__).resolve().parent / "fonts"
    reference_app_dir: Path = Path(__file__).resolve().parent

    # Rate limiting
    vision_api_delay: float = 0.1  # seconds between Vision API calls

    def __post_init__(self):
        self.input_pptx = Path(self.input_pptx)
        if self.output_pptx is None:
            stem = self.input_pptx.stem
            self.output_pptx = self.input_pptx.parent / f"{stem}_{self.target_lang}.pptx"
        else:
            self.output_pptx = Path(self.output_pptx)


def parse_args(argv=None) -> TranslationConfig:
    parser = argparse.ArgumentParser(
        description="Translate a PowerPoint presentation (editable text + image text)."
    )
    parser.add_argument("input_pptx", type=Path, help="Path to input .pptx file")
    parser.add_argument("target_lang", help="Target language code (e.g., en, zh-cn, ko)")
    parser.add_argument("--output", type=Path, default=None, help="Output .pptx path")
    parser.add_argument("--source-lang", default="ja", help="Source language (default: ja)")
    parser.add_argument("--skip-images", action="store_true", help="Skip image translation")
    parser.add_argument("--skip-text", action="store_true", help="Skip editable text translation")
    parser.add_argument("--use-docai", action="store_true", help="Use Document AI for font style detection")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    args = parser.parse_args(argv)
    return TranslationConfig(
        input_pptx=args.input_pptx,
        output_pptx=args.output,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        translate_text=not args.skip_text,
        translate_images=not args.skip_images,
        use_docai=args.use_docai,
        verbose=args.verbose,
    )


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("translate_pptx.log", encoding="utf-8"),
        ],
    )
