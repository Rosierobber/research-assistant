"""Status file, save record and hours."""
from __future__ import annotations

import json

from research_assistant.backup import SaveResult
from research_assistant.config import load_config
from research_assistant.hours import HoursCounter
from research_assistant.service import Status, read_save_record, save_record


def test_a_failed_save_keeps_the_last_good_time_and_shows_the_problem(tmp_path):
    cfg = load_config(tmp_path / "config.yaml")
    save_record(cfg, SaveResult("saved", "ok", "T1"))
    save_record(cfg, SaveResult("error", "No connection", "T2"))
    assert read_save_record(cfg)["saved_at"] == "T1" and read_save_record(cfg)["problem"] == "No connection"
    save_record(cfg, SaveResult("unchanged", "ok", "T3"))
    assert read_save_record(cfg)["saved_at"] == "T3" and not read_save_record(cfg)["problem"]


def test_status_parts_are_kept_apart(tmp_path):
    s = Status(tmp_path / "status.json")
    s.set("model", "working", "10%")
    s.set("restore", "ready")
    assert s.read()["model"]["text"] == "10%" and s.read()["restore"]["state"] == "ready"


def test_hours_count_running_time_only(tmp_path):
    h = HoursCounter(tmp_path, "space-a", cores=4)
    t = 1_000_000.0
    for _ in range(121):
        h.tick(t)
        t += 60
    t += 36_000                      # stopped for ten hours
    h.tick(t)
    h.tick(t + 60)
    (tmp_path / "space-b.json").write_text(json.dumps({"cores": 4, "months": {h.month(): 60, "2020-01": 999}}))
    m = h.this_month()
    assert m["hours"] == 3.0 and m["free_hours"] == 30.0 and m["left"] == 27.0


def test_damaged_hours_file_is_ignored(tmp_path):
    (tmp_path / "x.json").write_text("{oops")
    assert HoursCounter(tmp_path, "a", 4).this_month()["hours"] == 0


def test_an_answer_given_after_a_save_is_saved_too_within_seconds(tmp_path, monkeypatch):
    """A slow question once let a save go out before its answer was stored; the answer was then lost."""
    import sqlite3
    import subprocess
    import threading
    import time

    from research_assistant import service
    from research_assistant.backup import Backup
    from research_assistant.store import Store

    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(tmp_path / "saves.git")], check=True)
    cfg = load_config(tmp_path / "config.yaml")
    monkeypatch.setenv("RESEARCH_ASSISTANT_TEST_REPO", str(tmp_path / "saves.git"))
    monkeypatch.setattr(service, "LOOK_EVERY", 0.2)
    monkeypatch.setattr(service, "QUIET", 0.5)
    saves = []
    real = service.save_now
    monkeypatch.setattr(service, "save_now", lambda *a: saves.append(1) or real(*a))
    s = service.Service(cfg)
    s.restored.set()

    def saved_notes(folder):
        db = tmp_path / folder / "library.sqlite"
        r = Backup(str(tmp_path / "saves.git"), db, tmp_path / folder / "papers", tmp_path / folder / "work",
                   is_private=lambda: True).restore()
        assert r.ok, r.message
        with sqlite3.connect(db) as c:
            return [x[0] for x in c.execute("SELECT text FROM note ORDER BY id")]

    def write(text):
        with sqlite3.connect(cfg.database) as c:
            c.execute("CREATE TABLE IF NOT EXISTS note (id INTEGER PRIMARY KEY, text TEXT)")
            c.execute("INSERT INTO note (text) VALUES (?)", (text,))

    Store(cfg.database).close()
    write("before")
    t = threading.Thread(target=s.housekeeping, args=(900,), daemon=True)
    t.start()
    try:
        time.sleep(3)
        assert saved_notes("first") == ["before"]
        write("the answer")
        time.sleep(3)
        assert saved_notes("second") == ["before", "the answer"]
        assert len(saves) == 2                # no needless saves while nothing changes
    finally:
        s.stop.set()
        t.join(10)
