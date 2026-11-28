"""A tiny JSON file store, so an interrupted run resumes instead of paying again.

Each file is one dict {key: record}. Every put() rewrites the file atomically
(write to a temp file, then rename), so a crash never leaves half a file behind.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


class JsonStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.data: dict = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def __len__(self) -> int:
        return len(self.data)

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        text = json.dumps(self.data, indent=1, ensure_ascii=False, sort_keys=True)
        tmp.write_bytes((text + "\n").encode("utf-8"))  # bytes: same LF file on every OS
        os.replace(tmp, self.path)
