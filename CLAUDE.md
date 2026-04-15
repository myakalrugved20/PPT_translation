# PPTX Translation Application

## What This Is
Web application that translates PowerPoint presentations (editable text + text embedded in images) from Japanese to other languages. Has both a CLI tool and a staged web UI with editor.

## Architecture

### Two Modes
- **CLI**: `python translate_pptx.py japanese_edit_nonedit.pptx en` — batch translates everything, outputs a new PPTX
- **Web UI**: `python -m uvicorn app:app --port 8000` — staged pipeline with per-slide review and editing

### Module Responsibilities
| File | Purpose |
|------|---------|
| `app.py` | FastAPI web server, all API routes (18 endpoints) |
| `translator.py` | Google Cloud Translation v3 wrapper with batch support |
| `session_manager.py` | Session CRUD, JSON state on filesystem (`sessions/` dir) |
| `pptx_processor.py` | PPTX parsing, thumbnail generation, export builder |
| `batch_worker.py` | Background processing with SSE progress streaming |
| `pptx_text.py` | Editable text extraction/replacement via python-pptx |
| `pptx_images.py` | Image extraction/reinsertion (handles SVG, shared images) |
| `image_translator.py` | Image OCR → translate → inpaint → overlay pipeline (CLI) |
| `image_ops.py` | Vision OCR, LaMa inpainting, style analysis, font fitting, layer rendering |
| `image_utils.py` | Format conversion (WDP/GIF → PNG) |
| `config.py` | CLI config dataclass and argparse |
| `translate_pptx.py` | CLI entry point |
| `templates/index.html` | Single-page web UI |
| `static/app.js` | Frontend state machine, editors, autosave, SSE |
| `static/style.css` | Dark theme (Catppuccin-inspired) |

### Image Pipeline (`image_ops.py`)
All OCR / inpaint / style / render logic lives in `image_ops.py`, copied from the former sibling `image_to_image` project so this app is self-contained. Key entry points: `detect_text`, `inpaint_sequential`, `analyze_text_style`, `_fit_font_size`, `_normalize_font_sizes`, `render_layers_on_image`, `detect_font_styles_docai`, `match_region_style_spans`.

### Fonts
Font files (Noto Sans CJK, etc.) are in `fonts/` inside this project.

## Key Technical Details

### Translation
- Uses **Google Cloud Translation v3 API** (not deep_translator) for reliability and batch support
- Service account credentials at `project-e3488f99-018c-4f8e-b7b-825b30068c6b.json`
- Project ID: `project-e3488f99-018c-4f8e-b7b`
- Batch translates up to 100 texts per API call (~2s for 20 texts)
- `translator.py` is the single source for all translation calls

### PPTX Handling
- python-pptx cannot render slides — thumbnails use LibreOffice headless (`soffice --headless --convert-to png`) or a Pillow fallback
- SVG-only shapes (no raster fallback) are skipped — they're icons with no text
- Shared images (same partname) are replaced once, affecting all references
- Text replacement: all translated text goes into the first run, remaining runs cleared (preserves first run's formatting)
- Japanese text detection: regex for Hiragana/Katakana/CJK ranges

### Web UI Pipeline
1. **Upload** → parse PPTX, generate thumbnails, extract texts/images
2. **Process All** → batch translate text (v3 API), OCR images (Vision API), inpaint (LaMa), build layers
3. **Review/Edit** → per-slide tabs: Overview, Editable Text (side-by-side), Image Text (canvas + form controls)
4. **Export** → apply translations to PPTX, render image layers, download

### Session State
Sessions stored in `sessions/{uuid}/` with:
- `session.json` — master state
- `slides/slide_NNN.json` — per-slide texts, image regions, layer metadata
- `slides/slide_NNN_thumb.png` — thumbnails
- `images/img_NNN_original.png` and `img_NNN_clean.png`
- Auto-cleaned after 24 hours

## Commands

```bash
# Web UI
python -m uvicorn app:app --host 127.0.0.1 --port 8000

# CLI (standalone)
python translate_pptx.py japanese_edit_nonedit.pptx en
python translate_pptx.py input.pptx en --skip-images   # text only
python translate_pptx.py input.pptx en --skip-text      # images only

# Install dependencies
pip install -r requirements.txt
```

## Environment Variables (`.env`)
- `GOOGLE_APPLICATION_CREDENTIALS` — path to service account JSON
- `GOOGLE_DOCAI_PROCESSOR` — Document AI processor resource name (optional, for font style detection)
- `CUDA_VISIBLE_DEVICES` — set to empty string to force CPU-only inpainting (LaMa uses GPU when available by default)

## Common Issues
- **Thumbnail quality**: Install LibreOffice for proper slide rendering; Pillow fallback can't render Japanese text or shapes
- **Port in use**: Kill existing server with `taskkill //PID <pid> //F` before restarting
