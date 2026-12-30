"""Counts the hours the codespace runs each month, so the free allowance is not a surprise.

The app cannot read the GitHub bill, so this is its own count: minutes while the app is running, per
codespace, added up over all codespaces that saved to the private repo.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

FREE_CORE_HOURS = 120        # GitHub Free, personal account, per month


class HoursCounter:
    def __init__(self, folder: Path, name: str = "", cores: int | None = None):
        self.folder = Path(folder)
        self.name = re.sub(r"[^A-Za-z0-9_-]", "-", name or os.environ.get("CODESPACE_NAME") or "this-computer")
        self.cores = cores or os.cpu_count() or 4
        self._last: float | None = None

    @staticmethod
    def month() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    def tick(self, clock: float | None = None) -> None:
        """Call about once a minute. A long gap means the codespace was stopped, and is not counted."""
        t = time.time() if clock is None else clock
        if self._last is not None and 0 < t - self._last < 300:
            f = self.folder / f"{self.name}.json"
            data = self._read(f)
            month = data.setdefault("months", {})
            month[self.month()] = round(month.get(self.month(), 0) + (t - self._last) / 60, 2)
            data["cores"] = self.cores
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, f)
        self._last = t

    @staticmethod
    def _read(f: Path) -> dict:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def this_month(self) -> dict:
        hours = core_hours = 0.0
        for f in self.folder.glob("*.json"):
            d = self._read(f)
            h = d.get("months", {}).get(self.month(), 0) / 60
            hours += h
            core_hours += h * d.get("cores", 4)
        return {"hours": round(hours, 1), "free_hours": round(FREE_CORE_HOURS / self.cores, 1),
                "left": round(max(0.0, FREE_CORE_HOURS - core_hours) / self.cores, 1)}
