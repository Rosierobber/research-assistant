"""Runs the whole app in the codespace: python -m research_assistant.service

Starts the page first, then restores saved work, starts Ollama, gets the language model, and from then
on saves every 15 minutes and counts the hours. What it is doing is written to data/status.json, which
the page shows. A part that stops is started again. When the codespace stops, it saves once more.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .backup import Backup, SaveResult, now
from .config import Config, load_config
from .hours import HoursCounter

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- shared with the page
class Status:
    """data/status.json: {part: {"state": waiting/working/ready/problem, "text": ..., "at": ...}}"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def set(self, part: str, state: str, text: str = "") -> None:
        with self._lock:
            data = self.read()
            data[part] = {"state": state, "text": text, "at": now()}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self.path)


LOOK_EVERY = 5.0      # seconds between looks for changes
QUIET = 5.0           # a change is saved once nothing has changed for this long


def save_record(cfg: Config, result: SaveResult) -> None:
    """Remember the last save that worked, and the last problem (shown until a save works)."""
    f = cfg.data_dir / "last_save.json"
    old = read_save_record(cfg)
    new = {"saved_at": result.at, "problem": ""} if result.ok else \
        {"saved_at": old.get("saved_at", ""), "problem": result.message}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(new, message=result.message)), encoding="utf-8")
    os.replace(tmp, f)


def read_save_record(cfg: Config) -> dict:
    try:
        return json.loads((cfg.data_dir / "last_save.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def make_backup(cfg: Config) -> Backup:
    test_repo = os.environ.get("RESEARCH_ASSISTANT_TEST_REPO", "")
    if test_repo and Path(test_repo).is_dir():       # automatic tests: a folder on this machine, never the internet
        return Backup(test_repo, cfg.database, cfg.papers_dir, cfg.data_dir / "backup",
                      usage=cfg.data_dir / "usage", is_private=lambda: True)
    return Backup(str(cfg.backup.get("repo") or ""), cfg.database, cfg.papers_dir, cfg.data_dir / "backup",
                  usage=cfg.data_dir / "usage")


def save_now(cfg: Config, reason: str) -> SaveResult:
    result = make_backup(cfg).save(reason)
    save_record(cfg, result)
    return result


# --------------------------------------------------------------------------- Ollama
# One model at a time. Its prompt cache may grow to 8 GB by default, which made a 16 GB machine run out
# of memory in tests, so it is held at 0.5 GB.
OLLAMA_ENV = {"OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NUM_PARALLEL": "1", "LLAMA_ARG_CACHE_RAM": "512"}


def ollama_get(host: str, path: str, timeout: float = 5) -> dict | None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(host.rstrip("/") + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return None


def has_model(host: str, model: str) -> bool:
    tags = ollama_get(host, "/api/tags") or {}
    want = model if ":" in model else model + ":latest"
    return any(m.get("name") == want for m in tags.get("models", []))


def pull_model(host: str, model: str, say) -> None:
    """Download a model, with progress. Raises OSError or RuntimeError; a second call goes on where it stopped."""
    req = urllib.request.Request(host.rstrip("/") + "/api/pull", method="POST",
                                 data=json.dumps({"model": model}).encode(), headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    shown = ""
    with opener.open(req, timeout=300) as r:
        for line in r:
            d = json.loads(line)
            if d.get("error"):
                raise RuntimeError(d["error"])
            if d.get("total"):
                text = f"{100 * d.get('completed', 0) // d['total']}% of {d['total'] / 1e9:.1f} GB"
                if text != shown and d["total"] > 1e8:
                    say(text)
                    shown = text


# --------------------------------------------------------------------------- the service
class Service:
    def __init__(self, cfg: Config, port: int = 8501):
        self.cfg, self.port = cfg, port
        self.status = Status(cfg.data_dir / "status.json")
        self.hours = HoursCounter(cfg.data_dir / "usage")
        self.stop = threading.Event()
        self.children: dict[str, subprocess.Popen] = {}
        self.logs = cfg.data_dir / "logs"
        self.restored = threading.Event()

    def _spawn(self, name: str, args: list[str], env: dict | None = None) -> None:
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.logs / f"{name}.log"
        if log.exists() and log.stat().st_size > 5_000_000:
            log.unlink()
        with open(log, "ab") as fh:
            self.children[name] = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT,
                                                   env={**os.environ, **(env or {})}, start_new_session=True)

    def start_page(self) -> None:
        self._spawn("page", [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.port",
                             str(self.port), "--server.headless", "true"])

    def start_ollama(self) -> bool:
        host = self.cfg.llm["host"]
        if ollama_get(host, "/api/version"):
            return True
        exe = shutil.which("ollama") or next((p for p in ("/usr/local/bin/ollama", str(ROOT / "data/ollama/bin/ollama"))
                                              if Path(p).exists()), None)
        if exe is None:
            self.status.set("model", "problem", "The language model program (Ollama) is not installed. "
                                                "Rebuild the codespace: press F1, type 'Rebuild Container', press Enter.")
            return False
        self._spawn("ollama", [exe, "serve"], OLLAMA_ENV)
        for _ in range(60):
            if ollama_get(host, "/api/version") or self.stop.wait(1):
                return True
        self.status.set("model", "problem", "The language model program did not start. The app tries again by itself.")
        return False

    def model_loop(self) -> None:
        """Keeps Ollama running and the models there. Tries again after a problem."""
        host = self.cfg.llm["host"]
        while not self.stop.is_set():
            try:
                if self.start_ollama():
                    for model in dict.fromkeys([self.cfg.llm["model"], self.cfg.llm.get("writer_model") or ""]):
                        if model and not has_model(host, model):
                            say = lambda t, m=model: self.status.set("model", "working", f"Downloading {m}: {t}")
                            say("starting")
                            pull_model(host, model, say)
                    self.status.set("model", "ready", self.cfg.llm["model"])
                    self.stop.wait(60)
                    continue
            except (OSError, RuntimeError, ValueError) as exc:
                self.status.set("model", "problem", f"The language model could not be downloaded ({exc}). "
                                                    "The app tries again every minute.")
            self.stop.wait(60)

    def restore(self) -> None:
        self.status.set("restore", "working", "Looking for your saved work")
        result = make_backup(self.cfg).restore()
        if result.ok:
            self.status.set("restore", "ready", result.message)
        else:
            self.status.set("restore", "problem", result.message)
            save_record(self.cfg, result)
        self.restored.set()

    def _changed_at(self) -> float:
        """When the user's work last changed (database or PDFs)."""
        files = [self.cfg.database, Path(str(self.cfg.database) + "-wal"), *self.cfg.papers_dir.rglob("*")]
        return max((f.stat().st_mtime for f in files if f.exists()), default=0.0)

    def housekeeping(self, every: float) -> None:
        """A save every 15 minutes, and also seconds after the last change: a codespace can be stopped or
        deleted without warning, so waiting longer could lose the newest answer."""
        last = time.time()
        saved_change = 0.0
        ticked = time.time()
        while not self.stop.wait(LOOK_EVERY):
            if time.time() - ticked >= 30:
                self.hours.tick()
                ticked = time.time()
            for name, start in (("page", self.start_page),):
                child = self.children.get(name)
                if child and child.poll() is not None:
                    start()
            if not self.restored.is_set():
                continue
            changed = self._changed_at()
            if time.time() - last >= every or (changed > saved_change and time.time() - changed > QUIET):
                if save_now(self.cfg, "auto-save").ok:
                    saved_change = changed
                    last = time.time()
                else:
                    last = time.time() - every + 120         # a problem: try again in two minutes
                    saved_change = changed

    def run(self) -> None:
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (self.cfg.data_dir / "status.json").unlink(missing_ok=True)
        self.status.set("restore", "waiting")
        self.status.set("model", "working", "Starting")
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(s, lambda *_: self.stop.set())
        self.hours.tick()
        self.start_page()
        threading.Thread(target=self.restore, daemon=True).start()
        threading.Thread(target=self.model_loop, daemon=True).start()
        self.housekeeping(float(self.cfg.backup.get("every_minutes", 15)) * 60)
        self.hours.tick()
        if self.restored.is_set():
            save_now(self.cfg, "before stopping")
        for child in self.children.values():
            child.terminate()


def already_running(cfg: Config) -> bool:
    f = cfg.data_dir / "service.pid"
    try:
        pid = int(f.read_text())
        return b"research_assistant.service" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return False


def main() -> int:
    cfg = load_config(ROOT / "config.yaml")
    if already_running(cfg):
        print("The app is already running.")
        return 0
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.data_dir / "service.pid").write_text(str(os.getpid()))
    Service(cfg).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
