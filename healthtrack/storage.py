"""Save symptom-check results as local JSON files.

Ids are UUIDs, so a request cannot choose a path outside the save directory.
Files are created only after the payload has already been validated.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


class StorageError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class ResultStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, result: dict[str, object]) -> dict[str, object]:
        self.directory.mkdir(parents=True, exist_ok=True)
        record_id = str(uuid.uuid4())
        record = {
            "id": record_id,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "result": result,
        }
        path = self._path_for(record_id)
        path.write_text(json.dumps(record, indent=2) + "\n")
        os.chmod(path, 0o600)
        return record

    def get(self, record_id: str) -> dict[str, object]:
        path = self._path_for(record_id)
        if not path.is_file():
            raise StorageError(404, "That saved result does not exist.")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise StorageError(500, "That saved result could not be read.") from exc
        if not isinstance(data, dict):
            raise StorageError(500, "That saved result could not be read.")
        return data

    def list_results(self, limit: int = 50) -> list[dict[str, object]]:
        if not self.directory.exists():
            return []
        records = []
        for path in self.directory.glob("*.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            result = data.get("result") if isinstance(data.get("result"), dict) else {}
            predictions = result.get("predictions") if isinstance(result.get("predictions"), list) else []
            if predictions and isinstance(predictions[0], dict):
                summary = str(predictions[0].get("condition") or "Saved result")
            else:
                summary = "No prediction"
            records.append(
                {
                    "id": data.get("id"),
                    "saved_at": data.get("saved_at"),
                    "status": result.get("status"),
                    "summary": summary,
                }
            )
        records.sort(key=lambda item: str(item.get("saved_at") or ""), reverse=True)
        return records[:limit]

    def _path_for(self, record_id: str) -> Path:
        if not UUID_RE.fullmatch(record_id or ""):
            raise StorageError(400, "That saved result id is not valid.")
        root = self.directory.resolve()
        path = (root / f"{record_id}.json").resolve()
        if path.parent != root:
            raise StorageError(400, "That saved result id is not valid.")
        return path
