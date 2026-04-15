"""Session management: creation, state persistence, cleanup."""

import json
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SESSIONS_DIR = Path(__file__).parent / "sessions"
SESSIONS_DIR.mkdir(exist_ok=True)


def create_session(source_lang: str, target_lang: str, original_filename: str) -> dict:
    """Create a new session folder and initial state."""
    session_id = uuid.uuid4().hex[:16]
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "slides").mkdir()
    (session_dir / "images").mkdir()

    state = {
        "session_id": session_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "original_filename": original_filename,
        "slide_count": 0,
        "processing_status": "idle",
        "processing_stats": {
            "text_paragraphs_total": 0,
            "text_translated": 0,
            "text_failed": 0,
            "images_total": 0,
            "images_translated": 0,
            "images_skipped": 0,
            "images_failed": 0,
        },
        "export_ready": False,
    }
    save_session(session_id, state)
    return state


def get_session_dir(session_id: str) -> Path:
    return SESSIONS_DIR / session_id


def load_session(session_id: str) -> dict:
    path = SESSIONS_DIR / session_id / "session.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save_session(session_id: str, state: dict):
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    path = SESSIONS_DIR / session_id / "session.json"
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def load_slide(session_id: str, slide_num: int) -> dict:
    path = SESSIONS_DIR / session_id / "slides" / f"slide_{slide_num:03d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save_slide(session_id: str, slide_num: int, data: dict):
    path = SESSIONS_DIR / session_id / "slides" / f"slide_{slide_num:03d}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def session_exists(session_id: str) -> bool:
    return (SESSIONS_DIR / session_id / "session.json").exists()


def cleanup_old_sessions(max_age_hours: int = 24):
    """Delete sessions older than max_age_hours."""
    now = datetime.now(timezone.utc)
    for session_dir in SESSIONS_DIR.iterdir():
        if not session_dir.is_dir():
            continue
        session_file = session_dir / "session.json"
        if not session_file.exists():
            continue
        try:
            state = json.loads(session_file.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(state["created_at"])
            age_hours = (now - created).total_seconds() / 3600
            if age_hours > max_age_hours:
                shutil.rmtree(session_dir, ignore_errors=True)
                logger.info(f"Cleaned up old session: {session_dir.name}")
        except Exception:
            pass
