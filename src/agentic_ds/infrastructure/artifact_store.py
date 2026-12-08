"""Local artifact store: random internal names, no user-controlled paths."""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from pathlib import Path

from agentic_ds.domain.schemas import ArtifactRecord

_RUN_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")


class ArtifactStore:
    """Stores report artifacts under `<base>/runs/<run_id>/<random>.<ext>`."""

    def __init__(self, base_dir: Path) -> None:
        self._base = Path(base_dir).resolve()

    def _run_dir(self, run_id: str) -> Path:
        if not _RUN_ID.match(run_id):
            raise ValueError("Invalid run id.")
        path = (self._base / "runs" / run_id).resolve()
        if not path.is_relative_to(self._base):
            raise ValueError("Path escapes the artifact directory.")
        return path

    def save(self, run_id: str, artifact_type: str, extension: str, content: bytes,
             content_type: str) -> ArtifactRecord:
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"{uuid.uuid4().hex}.{re.sub(r'[^a-z0-9]', '', extension.lower())}"
        path.write_bytes(content)
        return ArtifactRecord(
            artifact_type=artifact_type, storage_uri=str(path.relative_to(self._base)),
            content_type=content_type, size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest())

    def delete_run(self, run_id: str) -> None:
        shutil.rmtree(self._run_dir(run_id), ignore_errors=True)