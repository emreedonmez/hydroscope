"""Shared browser-origin policy for the local HTTP API and replay socket."""

import os
from urllib.parse import urlsplit


def browser_origins() -> list[str]:
    value = os.getenv("HYDROSCOPE_CORS", "http://127.0.0.1:5173,http://localhost:5173")
    origins = [entry.strip() for entry in value.split(",") if entry.strip()]
    for entry in origins:
        parsed = urlsplit(entry)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or "*" in entry
            or entry != f"{parsed.scheme}://{parsed.netloc}"
            or any(c.isspace() for c in entry)
            or parsed.port == 0
        ):
            raise ValueError("HYDROSCOPE_CORS requires explicit HTTP(S) origins")
    return origins
