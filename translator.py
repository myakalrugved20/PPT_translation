"""Google Cloud Translation v3 API wrapper with batch support.

Uses the official google-cloud-translate library which has much higher
quotas than the free deep_translator and supports batch translation
(up to 1024 texts per request).
"""

import logging
import os
from functools import lru_cache

logger = logging.getLogger(__name__)

_client = None
_project_id = None
_BATCH_SIZE = 100  # Google v3 supports up to 1024, but 100 is safe


def _init_client():
    """Lazy-initialize the Translation v3 client."""
    global _client, _project_id
    if _client is not None:
        return

    from google.cloud import translate_v3 as translate

    # Get project ID from credentials file
    creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if creds_path and os.path.exists(creds_path):
        import json
        with open(creds_path) as f:
            creds = json.load(f)
            _project_id = creds.get("project_id", "")

    if not _project_id:
        raise RuntimeError(
            "Could not determine GCP project ID. "
            "Set GOOGLE_APPLICATION_CREDENTIALS to a service account JSON file."
        )

    _client = translate.TranslationServiceClient()
    logger.info(f"Translation v3 client initialized (project: {_project_id})")


def translate_batch(texts: list[str], source_lang: str, target_lang: str) -> list[str]:
    """Translate a list of texts using Google Cloud Translation v3.

    Supports batches of any size (automatically chunked).
    Returns list of translated strings, same length as input.
    """
    if not texts:
        return []

    _init_client()

    # Map source language codes
    src = _normalize_lang(source_lang)
    tgt = _normalize_lang(target_lang)

    parent = f"projects/{_project_id}/locations/global"
    results = [""] * len(texts)

    # Process in chunks of BATCH_SIZE
    for start in range(0, len(texts), _BATCH_SIZE):
        chunk = texts[start:start + _BATCH_SIZE]
        try:
            response = _client.translate_text(
                contents=chunk,
                source_language_code=src if src != "auto" else None,
                target_language_code=tgt,
                parent=parent,
                mime_type="text/plain",
            )
            for i, translation in enumerate(response.translations):
                results[start + i] = translation.translated_text
        except Exception as e:
            logger.error(f"Batch translation failed (chunk {start}-{start+len(chunk)}): {e}")
            # Fall back to returning originals for this chunk
            for i, text in enumerate(chunk):
                results[start + i] = text

    return results


def translate_single(text: str, source_lang: str, target_lang: str) -> str:
    """Translate a single text string."""
    results = translate_batch([text], source_lang, target_lang)
    return results[0] if results else text


def _normalize_lang(code: str) -> str:
    """Normalize language codes for the v3 API."""
    mapping = {
        "ja": "ja",
        "en": "en",
        "auto": "auto",
        "zh-cn": "zh-CN",
        "zh-tw": "zh-TW",
    }
    return mapping.get(code, code)
