"""Canonical JSON and short hashes, shared by the stored-set keys and the caches."""

import hashlib
import json
from typing import Any


def canonical_json(obj: Any) -> str:  # noqa: ANN401
    """Return the canonical JSON text used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def short_hash(text: str) -> str:
    """Return the first 8 hex characters of the SHA-256 of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
