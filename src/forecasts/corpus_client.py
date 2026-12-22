"""The only door from ``src.forecasts`` to the corpus: the running server's HTTP API.

Chroma serialises writes only inside one process, so nothing here opens the store; ``serve``
stays its sole holder (readme "One process per Chroma store", plan §03 constraints).
"""

from __future__ import annotations

from typing import Any

import httpx

from src.forecasts.models import ChunkText

DEFAULT_SERVER = "http://127.0.0.1:8000"


class CorpusError(RuntimeError):
    pass


class CorpusClient:
    def __init__(self, base_url: str = DEFAULT_SERVER, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout)

    def _get(self, path: str) -> Any:
        try:
            response = self._http.get(path)
        except httpx.HTTPError as exc:
            raise CorpusError(
                f"transcript·lab server not reachable at {self.base_url} ({exc}); "
                "start it with `uv run python -m src.cli serve`"
            ) from exc
        if response.status_code >= 400:
            raise CorpusError(f"GET {path} -> HTTP {response.status_code}: {response.text[:200]}")
        return response.json()

    def videos(self) -> list[dict[str, Any]]:
        return list(self._get("/api/corpus").get("videos", []))

    def chunks(self, video_id: str) -> list[ChunkText]:
        data = self._get(f"/api/corpus/{video_id}/chunks")
        chunks = [ChunkText.model_validate(c) for c in data.get("chunks", [])]
        return sorted(chunks, key=lambda c: c.chunk_index)

    def enqueue_video(self, video_id: str) -> str:
        url = f"https://www.youtube.com/watch?v={video_id}"
        try:
            response = self._http.post("/api/index/queue", json={"mode": "video", "url": url})
        except httpx.HTTPError as exc:
            raise CorpusError(f"enqueue {video_id} failed: {exc}") from exc
        if response.status_code >= 400:
            raise CorpusError(f"enqueue {video_id} -> HTTP {response.status_code}")
        return str(response.json()["id"])

    def jobs(self) -> list[dict[str, Any]]:
        return list(self._get("/api/index/queue").get("jobs", []))
