"""Long work in the background, so the page stays usable: filling the table, comparing claims.

One task at a time. Every finished piece is saved at once, so stopping, closing the page or a stopped
codespace loses at most the piece being worked on; pressing the button again goes on from there.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class State:
    name: str = ""
    running: bool = False
    text: str = ""
    done: int = 0
    total: int = 0
    problem: str = ""
    message: str = ""              # the outcome, once finished
    started: float = 0.0


class Worker:
    def __init__(self) -> None:
        self.state = State()
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def start(self, name: str, work: Callable[[Callable[[int, int, str], None], Callable[[], bool]], str]) -> bool:
        """`work(say, stop)` returns the message for the user. False when something else is running."""
        with self._lock:
            if self.state.running:
                return False
            self._stop.clear()
            self.state = state = State(name, True, "Starting", started=time.time())

        def say(done: int, total: int, text: str) -> None:
            state.done, state.total, state.text = done, total, text

        def run() -> None:
            try:
                state.message = work(say, self._stop.is_set)
            except Exception as exc:       # shown on the page, with what to do
                state.problem = f"{exc}" if type(exc).__name__ == "LLMUnavailable" else f"{type(exc).__name__}: {exc}"
            finally:
                state.running = False

        threading.Thread(target=run, daemon=True).start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self.state.text = "Stopping after this step"
