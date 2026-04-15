"""FastAPI web application for PPTX translation."""

import asyncio
import io
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

if sys.stdout.encoding and sys.stdout.encoding.lower().startswith("cp"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastapi import FastAPI, UploadFile, Form, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sse_starlette.sse import EventSourceResponse

import session_manager as sm
import pptx_processor as proc
import batch_worker as bw
import image_ops

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="PPTX Translator")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.mount("/fonts", StaticFiles(directory=str(BASE_DIR / "fonts")), name="fonts")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pptx_web.log", encoding="utf-8"),
    ],
)

# Cleanup old sessions on startup
sm.cleanup_old_sessions(max_age_hours=24)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/languages")
async def languages():
    from deep_translator import GoogleTranslator
    langs = GoogleTranslator(source="auto", target="en").get_supported_languages(as_dict=True)
    return JSONResponse(content=langs)


# ── Upload ────────────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_pptx(
    file: UploadFile,
    source_lang: str = Form("ja"),
    target_lang: str = Form("en"),
):
    if not file.filename or not file.filename.endswith(".pptx"):
        raise HTTPException(status_code=400, detail="Please upload a .pptx file")

    # Create session
    session = sm.create_session(source_lang, target_lang, file.filename)
    session_id = session["session_id"]
    session_dir = sm.get_session_dir(session_id)

    # Save uploaded file
    pptx_path = session_dir / "uploaded.pptx"
    content = await file.read()
    pptx_path.write_bytes(content)

    # Parse PPTX (synchronous, fast)
    try:
        session = proc.parse_and_setup_session(session_id, pptx_path)
    except Exception as e:
        logger.error(f"Failed to parse PPTX: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to parse PPTX: {e}")

    # Build slide summary for response
    slides = []
    for i in range(1, session["slide_count"] + 1):
        slide_data = sm.load_slide(session_id, i)
        slides.append({
            "slide_num": i,
            "has_text": len(slide_data["editable_texts"]) > 0,
            "text_count": len(slide_data["editable_texts"]),
            "has_images": len(slide_data["images"]) > 0,
            "image_count": len(slide_data["images"]),
            "stage": slide_data["stage"],
        })

    return {
        "session_id": session_id,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "slide_count": session["slide_count"],
        "original_filename": file.filename,
        "slides": slides,
    }


# ── Session & Slide Data ─────────────────────────────────────────────────

@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    if not sm.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return sm.load_session(session_id)


@app.get("/api/session/{session_id}/slide/{slide_num}")
async def get_slide(session_id: str, slide_num: int):
    if not sm.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        return sm.load_slide(session_id, slide_num)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")


@app.get("/api/session/{session_id}/slide/{slide_num}/thumbnail")
async def get_thumbnail(session_id: str, slide_num: int):
    path = sm.get_session_dir(session_id) / "slides" / f"slide_{slide_num:03d}_thumb.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/session/{session_id}/image/{image_id}/original")
async def get_original_image(session_id: str, image_id: str):
    session_dir = sm.get_session_dir(session_id)
    path = session_dir / "images" / f"{image_id}_original.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/session/{session_id}/image/{image_id}/clean")
async def get_clean_image(session_id: str, image_id: str):
    session_dir = sm.get_session_dir(session_id)
    path = session_dir / "images" / f"{image_id}_clean.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clean image not found")
    return FileResponse(str(path), media_type="image/png")


# ── Batch Processing ─────────────────────────────────────────────────────

@app.post("/api/session/{session_id}/process")
async def start_processing(session_id: str):
    if not sm.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")

    session = sm.load_session(session_id)
    if session["processing_status"] == "processing":
        return {"status": "already_processing"}

    # Start background task
    asyncio.create_task(bw.process_session(session_id))
    return {"status": "started"}


@app.get("/api/session/{session_id}/progress")
async def session_progress(session_id: str):
    if not sm.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")

    queue = bw.register_listener(session_id)

    async def event_generator():
        try:
            while True:
                event = await asyncio.wait_for(queue.get(), timeout=300)
                if event["type"] == "done":
                    yield {"event": "done", "data": "{}"}
                    break
                yield {
                    "event": event["type"],
                    "data": json.dumps(event["data"], ensure_ascii=False),
                }
        except asyncio.TimeoutError:
            yield {"event": "timeout", "data": "{}"}
        finally:
            bw.unregister_listener(session_id, queue)

    return EventSourceResponse(event_generator())


# ── Text Editing ──────────────────────────────────────────────────────────

@app.put("/api/session/{session_id}/slide/{slide_num}/text/{para_id}")
async def update_text(session_id: str, slide_num: int, para_id: str, request: Request):
    body = await request.json()
    slide_data = sm.load_slide(session_id, slide_num)

    for para in slide_data["editable_texts"]:
        if para["para_id"] == para_id:
            para["translated_text"] = body.get("translated_text", para["translated_text"])
            para["user_edited"] = True
            para["status"] = "edited"
            sm.save_slide(session_id, slide_num, slide_data)
            return {"status": "saved", "para_id": para_id}

    raise HTTPException(status_code=404, detail="Paragraph not found")


@app.post("/api/session/{session_id}/slide/{slide_num}/retranslate-text")
async def retranslate_text(session_id: str, slide_num: int, request: Request):
    body = await request.json()
    para_id = body.get("para_id")

    slide_data = sm.load_slide(session_id, slide_num)
    session = sm.load_session(session_id)

    from translator import translate_single
    import asyncio

    for para in slide_data["editable_texts"]:
        if para["para_id"] == para_id:
            translated = await asyncio.to_thread(
                translate_single,
                para["original_text"],
                session["source_lang"],
                session["target_lang"],
            )
            para["translated_text"] = translated
            para["status"] = "success" if translated != para["original_text"] else "failed"
            para["user_edited"] = False
            sm.save_slide(session_id, slide_num, slide_data)
            return {
                "para_id": para_id,
                "translated_text": translated,
                "status": para["status"],
            }

    raise HTTPException(status_code=404, detail="Paragraph not found")


# ── Image Layer Editing ───────────────────────────────────────────────────

@app.put("/api/session/{session_id}/slide/{slide_num}/image/{image_id}/layer/{layer_id}")
async def update_layer(
    session_id: str, slide_num: int, image_id: str, layer_id: str, request: Request
):
    body = await request.json()
    slide_data = sm.load_slide(session_id, slide_num)

    for img in slide_data["images"]:
        if img["image_id"] == image_id:
            for region in img["regions"]:
                if region["layer_id"] == layer_id:
                    # Update allowed fields
                    for key in ("translated_text", "fontSize", "color", "fontWeight",
                                "fontStyle", "alignment", "angle", "opacity", "x", "y",
                                "width", "height"):
                        if key in body:
                            region[key] = body[key]
                    region["user_edited"] = True
                    region["status"] = "edited"
                    sm.save_slide(session_id, slide_num, slide_data)
                    return {"status": "saved"}

    raise HTTPException(status_code=404, detail="Layer not found")


@app.post("/api/session/{session_id}/slide/{slide_num}/retranslate-image-region")
async def retranslate_image_region(
    session_id: str, slide_num: int, request: Request
):
    body = await request.json()
    image_id = body.get("image_id")
    layer_id = body.get("layer_id")

    slide_data = sm.load_slide(session_id, slide_num)
    session = sm.load_session(session_id)

    from translator import translate_single
    import asyncio as _aio

    for img in slide_data["images"]:
        if img["image_id"] == image_id:
            for region in img["regions"]:
                if region["layer_id"] == layer_id:
                    translated = await _aio.to_thread(
                        translate_single,
                        region["original_text"],
                        session["source_lang"],
                        session["target_lang"],
                    )
                    region["translated_text"] = translated
                    region["status"] = "success"
                    region["user_edited"] = False

                    # Re-fit font size
                    fit_w = region.get("fitWidth", region["width"])
                    fit_h = region.get("fitHeight", region["height"])
                    is_bold = region.get("fontWeight") == "bold"
                    orig_fs = region.get("originalFontSize", 16)
                    region["fontSize"] = image_ops._fit_font_size(
                        translated, session["target_lang"],
                        fit_w, fit_h, bold=is_bold, max_size=orig_fs,
                    )

                    sm.save_slide(session_id, slide_num, slide_data)
                    return {
                        "layer_id": layer_id,
                        "translated_text": translated,
                        "fontSize": region["fontSize"],
                        "status": "success",
                    }

    raise HTTPException(status_code=404, detail="Region not found")


@app.post("/api/session/{session_id}/slide/{slide_num}/image/{image_id}/render-preview")
async def render_image_preview(
    session_id: str, slide_num: int, image_id: str, request: Request
):
    """Render image with current layers and return as data URL."""
    body = await request.json()
    layers = body.get("layers", [])

    session_dir = sm.get_session_dir(session_id)
    session = sm.load_session(session_id)

    # Find clean image
    slide_data = sm.load_slide(session_id, slide_num)
    for img in slide_data["images"]:
        if img["image_id"] == image_id:
            clean_path = session_dir / img["clean_file"]
            if not clean_path.exists():
                # Fall back to original
                clean_path = session_dir / img["original_file"]

            from PIL import Image as PILImage
            import base64

            clean_img = PILImage.open(str(clean_path)).convert("RGB")
            rendered = image_ops.render_layers_on_image(
                clean_img, layers, session["target_lang"]
            )

            buf = io.BytesIO()
            rendered.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            return {"preview": f"data:image/png;base64,{b64}"}

    raise HTTPException(status_code=404, detail="Image not found")


# ── Autosave ──────────────────────────────────────────────────────────────

@app.post("/api/session/{session_id}/autosave")
async def autosave(session_id: str, request: Request):
    body = await request.json()
    changes = body.get("changes", [])
    saved = 0

    # Group changes by slide
    by_slide = {}
    for change in changes:
        sn = change.get("slide_num")
        if sn:
            by_slide.setdefault(sn, []).append(change)

    for slide_num, slide_changes in by_slide.items():
        slide_data = sm.load_slide(session_id, slide_num)

        for change in slide_changes:
            if change["type"] == "text":
                for para in slide_data["editable_texts"]:
                    if para["para_id"] == change.get("para_id"):
                        para["translated_text"] = change.get("translated_text", "")
                        para["user_edited"] = True
                        para["status"] = "edited"
                        saved += 1
                        break

            elif change["type"] == "image_layer":
                for img in slide_data["images"]:
                    if img["image_id"] == change.get("image_id"):
                        for region in img["regions"]:
                            if region["layer_id"] == change.get("layer_id"):
                                data = change.get("data", {})
                                for k, v in data.items():
                                    if k in region:
                                        region[k] = v
                                region["user_edited"] = True
                                saved += 1
                                break

            elif change["type"] == "editable_text_position":
                data = change.get("data", {})
                for para in slide_data["editable_texts"]:
                    if para["para_id"] == change.get("para_id"):
                        bounds = para.setdefault("shape_bounds_emu", {})
                        for src, dst in (("left_emu", "left"), ("top_emu", "top"),
                                         ("width_emu", "width"), ("height_emu", "height")):
                            if src in data:
                                bounds[dst] = int(data[src])
                        para["user_edited"] = True
                        saved += 1
                        break

            elif change["type"] == "image_position":
                data = change.get("data", {})
                for img in slide_data["images"]:
                    if img["image_id"] == change.get("image_id"):
                        pos = img.setdefault("position_emu", {})
                        for src, dst in (("left_emu", "left"), ("top_emu", "top"),
                                         ("width_emu", "width"), ("height_emu", "height")):
                            if src in data:
                                pos[dst] = int(data[src])
                        saved += 1
                        break

        sm.save_slide(session_id, slide_num, slide_data)

    return {"saved": saved}


# ── Export ────────────────────────────────────────────────────────────────

@app.post("/api/session/{session_id}/export")
async def export_pptx(session_id: str):
    if not sm.session_exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found")

    try:
        output_path = proc.build_export_pptx(session_id)
        return {"status": "ready", "filename": output_path.name}
    except Exception as e:
        logger.error(f"Export failed: {e}")
        raise HTTPException(status_code=500, detail=f"Export failed: {e}")


@app.get("/api/session/{session_id}/download")
async def download_pptx(session_id: str):
    session_dir = sm.get_session_dir(session_id)
    session = sm.load_session(session_id)
    output_path = session_dir / "output.pptx"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Export not ready")

    filename = session["original_filename"].replace(".pptx", f"_{session['target_lang']}.pptx")
    return FileResponse(
        str(output_path),
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        filename=filename,
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
