---
title: PPTX Translator
emoji: 🌐
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8000
pinned: false
license: mit
---

# PPTX Translator

Web app that translates PowerPoint presentations (editable text + text embedded in images) from Japanese (and other source languages) into a target language. Combines Google Cloud Translation, Google Vision OCR, LaMa inpainting, and python-pptx.

## Quick start (local)

```bash
python -m venv --system-site-packages venv
source venv/Scripts/activate   # Windows Git Bash; use venv/bin/activate on Linux/Mac
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000>.

### CLI

```bash
python translate_pptx.py input.pptx en
python translate_pptx.py input.pptx en --skip-images   # text only
python translate_pptx.py input.pptx en --skip-text     # images only
```

## Required environment variables

Set these in a local `.env` (never committed) or, for Hugging Face Spaces, in the Space's **Settings → Variables and secrets**:

| Name | Required | Purpose |
|---|---|---|
| `GOOGLE_APPLICATION_CREDENTIALS` | yes | Path to a Google service-account JSON with Vision + Translation + (optional) Document AI enabled. |
| `GOOGLE_APPLICATION_CREDENTIALS_JSON` | alt | Raw JSON body — used when a file can't be mounted (HF Spaces). The app writes it to `/tmp/gcloud_creds.json` at startup. |
| `GOOGLE_DOCAI_PROCESSOR` | no | `projects/<id>/locations/<region>/processors/<proc>` — enables Document AI font-style detection. |
| `CUDA_VISIBLE_DEVICES` | no | Set to `""` to force CPU-only LaMa inpainting. |

## Architecture

See `CLAUDE.md` for a full module map. High level:

- `app.py` — FastAPI server, all API routes, autosave, export.
- `pptx_processor.py` — PPTX parse, thumbnails, export builder (writes edited geometry back into the deck).
- `batch_worker.py` — background OCR/translate/inpaint pipeline with SSE progress.
- `image_ops.py` — Google Vision OCR, LaMa inpainting, style analysis, font fitting, layer rendering.
- `translator.py` — Google Cloud Translation v3 wrapper.
- `static/` + `templates/` — single-page UI with Fabric.js canvas editors.

## License

MIT
