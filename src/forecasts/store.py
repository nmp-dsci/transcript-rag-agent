"""Files under ``forecasts/<source>/``: the only state the ledger has (plan §03 data model)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter

from src.forecasts.models import (
    MarketTest,
    Mark,
    Resolution,
    Source,
    Thesis,
    ThesisEvidence,
    VideoExtraction,
)

FORECASTS_ROOT = Path("forecasts")

_theses = TypeAdapter(list[Thesis])
_evidence = TypeAdapter(dict[str, ThesisEvidence])
_tests = TypeAdapter(dict[str, MarketTest])
_resolutions = TypeAdapter(dict[str, Resolution])


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _dump(model: BaseModel) -> str:
    return model.model_dump_json(indent=2) + "\n"


class ForecastStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def for_source(cls, slug: str, base: Path = FORECASTS_ROOT) -> ForecastStore:
        return cls(base / slug)

    # source -----------------------------------------------------------------
    @property
    def source_path(self) -> Path:
        return self.root / "source.json"

    def read_source(self) -> Source | None:
        if not self.source_path.exists():
            return None
        return Source.model_validate_json(self.source_path.read_text(encoding="utf-8"))

    def write_source(self, source: Source) -> None:
        _atomic_write(self.source_path, _dump(source))

    # extractions ------------------------------------------------------------
    def extraction_path(self, video_id: str) -> Path:
        return self.root / "extractions" / f"{video_id}.json"

    def read_extraction(self, video_id: str) -> VideoExtraction | None:
        path = self.extraction_path(video_id)
        if not path.exists():
            return None
        return VideoExtraction.model_validate_json(path.read_text(encoding="utf-8"))

    def write_extraction(self, extraction: VideoExtraction) -> None:
        _atomic_write(self.extraction_path(extraction.video_id), _dump(extraction))

    def extractions(self) -> list[VideoExtraction]:
        folder = self.root / "extractions"
        if not folder.is_dir():
            return []
        found = [
            VideoExtraction.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(folder.glob("*.json"))
        ]
        return sorted(found, key=lambda x: (x.upload_date, x.video_id))

    # theses -----------------------------------------------------------------
    @property
    def theses_path(self) -> Path:
        return self.root / "theses.json"

    def read_theses(self) -> list[Thesis]:
        if not self.theses_path.exists():
            return []
        return _theses.validate_json(self.theses_path.read_text(encoding="utf-8"))

    def write_theses(self, theses: list[Thesis]) -> None:
        _atomic_write(self.theses_path, _theses.dump_json(theses, indent=2).decode() + "\n")

    # marks ------------------------------------------------------------------
    @property
    def marks_path(self) -> Path:
        return self.root / "marks.jsonl"

    def append_mark(self, mark: Mark) -> None:
        self.marks_path.parent.mkdir(parents=True, exist_ok=True)
        with self.marks_path.open("a", encoding="utf-8") as handle:
            handle.write(mark.model_dump_json() + "\n")

    def marks(self) -> dict[str, Mark]:
        """The last mark per thesis wins (append-only log)."""
        if not self.marks_path.exists():
            return {}
        latest: dict[str, Mark] = {}
        for line in self.marks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                mark = Mark.model_validate_json(line)
                latest[mark.thesis_id] = mark
        return latest

    # market evidence --------------------------------------------------------
    @property
    def evidence_path(self) -> Path:
        return self.root / "market.json"

    def read_evidence(self) -> dict[str, ThesisEvidence]:
        if not self.evidence_path.exists():
            return {}
        return _evidence.validate_json(self.evidence_path.read_text(encoding="utf-8"))

    def write_evidence(self, evidence: dict[str, ThesisEvidence]) -> None:
        _atomic_write(self.evidence_path, _evidence.dump_json(evidence, indent=2).decode() + "\n")

    # market tests and resolutions (s30 O1) ---------------------------------
    @property
    def tests_path(self) -> Path:
        return self.root / "tests.json"

    def read_tests(self) -> dict[str, MarketTest]:
        if not self.tests_path.exists():
            return {}
        return _tests.validate_json(self.tests_path.read_text(encoding="utf-8"))

    def write_tests(self, tests: dict[str, MarketTest]) -> None:
        _atomic_write(self.tests_path, _tests.dump_json(tests, indent=2).decode() + "\n")

    @property
    def resolutions_path(self) -> Path:
        return self.root / "resolutions.json"

    def read_resolutions(self) -> dict[str, Resolution]:
        if not self.resolutions_path.exists():
            return {}
        return _resolutions.validate_json(self.resolutions_path.read_text(encoding="utf-8"))

    def write_resolutions(self, resolutions: dict[str, Resolution]) -> None:
        text = _resolutions.dump_json(resolutions, indent=2).decode() + "\n"
        _atomic_write(self.resolutions_path, text)

    # runs and pages ---------------------------------------------------------
    def log_event(self, run: str, event: dict[str, Any]) -> None:
        path = self.root / "runs" / f"{run}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")

    def write_text(self, name: str, text: str) -> Path:
        path = self.root / name
        _atomic_write(path, text)
        return path
