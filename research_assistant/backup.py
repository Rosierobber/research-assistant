"""Save everything to the user's PRIVATE GitHub repo, and bring it back in a new codespace.

What is saved: the Library database (as plain text rows, so each save is small), the PDFs, and the
hours counter. The search index is not saved; it is rebuilt from the Library.

Safety rules:
- Before every save the repo is checked. If GitHub does not say it is private, nothing is sent.
- A save never forces and never rewrites history, so every earlier version stays in the repo.
- If the repo holds work this codespace has not seen (another codespace saved it, or the restore at
  the start failed), that work is first added to this codespace. Neither side is overwritten.
- A library that suddenly holds fewer papers than the last save is not saved over it.
- Restored files are checked against the checksums made when they were saved, before they are used.
- No key or token is ever stored: git uses the codespace's own GitHub sign-in.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from .gitsync import SyncError, run_git
from .store import Store

try:
    import fcntl
except ImportError:                      # Windows: tests only; the app runs in a codespace (Linux)
    fcntl = None

FORMAT = 1
PART_BYTES = 45_000_000                  # GitHub refuses files over 100 MB
BRANCH = "main"
# rebuilt from the Library, so not saved
_DERIVED = re.compile(r"^(sentence_fts.*|sentence_vec_done|passage_vec.*|sqlite_.*)$")
_IDENTITY = ["-c", "user.name=Research assistant", "-c", "user.email=research-assistant@localhost",
             "-c", "commit.gpgsign=false"]


class BackupError(RuntimeError):
    """Saving or restoring could not be done. The message says why and what to do next."""


@dataclass
class SaveResult:
    status: str          # saved / unchanged / error
    message: str
    at: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("saved", "unchanged")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- database <-> text files
def _encode(v: Any) -> Any:
    return {"b64": base64.b64encode(v).decode("ascii")} if isinstance(v, bytes) else v


def _decode(v: Any) -> Any:
    return base64.b64decode(v["b64"]) if isinstance(v, dict) else v


def _tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    return [r[0] for r in rows if not _DERIVED.match(r[0])]


def _parents_first(conn: sqlite3.Connection, tables: list[str]) -> list[str]:
    out: list[str] = []

    def add(t: str, seen: tuple = ()) -> None:
        if t in out or t in seen:
            return
        for fk in conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
            if fk[2] in tables:
                add(fk[2], (*seen, t))
        out.append(t)

    for t in tables:
        add(t)
    return out


def export_database(db: Path, out: Path) -> dict[str, int]:
    """Write every table as JSON lines, one file per paper where a table has a doc_id.
    Returns the number of rows per table. `out` is replaced."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        # a consistent copy, also while the app is writing
        src = sqlite3.connect(str(db), timeout=30)
        conn = sqlite3.connect(str(Path(tmp) / "copy.sqlite"))
        try:
            src.backup(conn)
            tables = _parents_first(conn, _tables(conn))
            schema = conn.execute(
                "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE sql IS NOT NULL "
                "ORDER BY type, name").fetchall()
            keep = [dict(type=r[0], name=r[1], sql=r[3]) for r in schema if r[2] in tables]
            (out / "schema.json").write_text(
                json.dumps({"tables": tables, "objects": keep}, indent=1, ensure_ascii=False), encoding="utf-8")
            counts = {}
            for t in tables:
                cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')]
                by_file: dict[str, list[str]] = {}
                counts[t] = 0
                for row in conn.execute(f'SELECT {", ".join(chr(34) + c + chr(34) for c in cols)} FROM "{t}" ORDER BY rowid'):
                    name = f"{t}.jsonl"
                    if "doc_id" in cols and t not in ("documents", "files"):
                        name = f"{t}/{re.sub(r'[^A-Za-z0-9_-]', '_', str(row[cols.index('doc_id')]))}.jsonl"
                    by_file.setdefault(name, []).append(
                        json.dumps(dict(zip(cols, map(_encode, row))), ensure_ascii=False, sort_keys=True))
                    counts[t] += 1
                for name, lines in by_file.items():
                    f = out / name
                    f.parent.mkdir(exist_ok=True)
                    f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            return counts
        finally:
            conn.close()
            src.close()


def merge_database(folder: Path, db: Path, expected: dict[str, int]) -> int:
    """Add the saved rows to the database at `db` (made if missing). Rows already there are kept as
    they are. All or nothing: if a saved row is missing afterwards, nothing is changed.
    Returns the number of rows added."""
    Store(db).close()
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    conn = sqlite3.connect(str(db), timeout=60, isolation_level=None)
    added = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        for o in schema["objects"]:
            if o["type"] == "table" and o["name"] not in have:
                conn.execute(o["sql"])
        for t in schema["tables"]:
            info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
            known = {r[1] for r in info}
            pk = [r[1] for r in info if r[5]]
            # a table numbered 1, 2, 3 ...: the same number can mean two different rows
            counter = pk[0] if len(pk) == 1 and next(r[2] for r in info if r[1] == pk[0]).upper() == "INTEGER" else ""
            seen = 0
            single = folder / f"{t}.jsonl"
            for f in [single] if single.exists() else sorted((folder / t).glob("*.jsonl")):
                # split on \n only: a text may hold other line-break characters
                for line in f.read_text(encoding="utf-8").split("\n"):
                    if not line:
                        continue
                    row = {k: _decode(v) for k, v in json.loads(line).items() if k in known}
                    seen += 1
                    if counter:
                        rest = [c for c in row if c != counter]
                        same = " AND ".join(f'"{c}" IS ?' for c in rest) or "1"
                        if conn.execute(f'SELECT 1 FROM "{t}" WHERE {same}', [row[c] for c in rest]).fetchone():
                            continue
                        if conn.execute(f'SELECT 1 FROM "{t}" WHERE "{counter}" = ?', (row[counter],)).fetchone():
                            row.pop(counter)          # number taken: the row gets the next free one
                    cols = list(row)
                    added += conn.execute(
                        f'INSERT OR IGNORE INTO "{t}" ({", ".join(chr(34) + c + chr(34) for c in cols)}) '
                        f'VALUES ({", ".join("?" * len(cols))})', [row[c] for c in cols]).rowcount
            total = conn.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
            if seen != expected.get(t, 0) or total < seen:
                raise BackupError(f"The saved copy is not complete (table {t}). Nothing was changed.")
        for o in schema["objects"]:
            if o["type"] != "table" and o["name"] not in have:
                conn.execute(o["sql"])
        conn.execute("COMMIT")
        return added
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


# --------------------------------------------------------------------------- PDFs
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _same_file(a: Path, b: Path) -> bool:
    return b.exists() and a.stat().st_size == b.stat().st_size and _sha(a) == _sha(b)


def copy_papers(src: Path, dst: Path) -> dict[str, dict]:
    """Copy PDFs into the backup folder; a very large one is cut into parts. Returns name -> checksum."""
    out: dict[str, dict] = {}
    dst.mkdir(parents=True, exist_ok=True)
    wanted: set[str] = set()
    for f in sorted(src.rglob("*")) if src.exists() else []:
        if not f.is_file() or f.name.endswith(".restoring"):
            continue
        name = f.relative_to(src).as_posix()
        size, sha = f.stat().st_size, _sha(f)
        parts = 0
        if size > PART_BYTES:
            data = f.read_bytes()
            pieces = [data[i:i + PART_BYTES] for i in range(0, size, PART_BYTES)]
            parts = len(pieces)
            for i, piece in enumerate(pieces):
                p = dst / f"{name}.part{i:03d}"
                p.parent.mkdir(parents=True, exist_ok=True)
                wanted.add(p.relative_to(dst).as_posix())
                if not p.exists() or p.read_bytes() != piece:
                    p.write_bytes(piece)
        else:
            p = dst / name
            p.parent.mkdir(parents=True, exist_ok=True)
            wanted.add(name)
            if not _same_file(f, p):
                shutil.copy2(f, p)
        out[name] = {"sha256": sha, "bytes": size, "parts": parts}
    for old in [p for p in dst.rglob("*") if p.is_file()]:
        if old.relative_to(dst).as_posix() not in wanted:
            old.unlink()                 # still in the repo's history
    return out


def restore_papers(src: Path, dst: Path, listing: dict[str, dict]) -> int:
    """Copy saved PDFs that are missing here. A different file with the same name is kept too."""
    added = 0
    for name, info in listing.items():
        if ".." in Path(name).parts or Path(name).is_absolute():
            raise BackupError(f"The saved copy holds an unsafe file name ({name}). Nothing was restored.")
        target = dst / name
        if target.exists():
            if _sha(target) == info["sha256"]:
                continue
            target = target.with_name(f"{target.stem}-{info['sha256'][:6]}{target.suffix}")
            if target.exists():
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        half = target.with_name(target.name + ".restoring")
        if info.get("parts"):
            with open(half, "wb") as fh:
                for i in range(info["parts"]):
                    fh.write((src / f"{name}.part{i:03d}").read_bytes())
        else:
            shutil.copy2(src / name, half)
        if _sha(half) != info["sha256"]:
            half.unlink()
            raise BackupError(f"The saved copy of {name} is damaged (checksum differs). It was not used. "
                              "Earlier versions are in the private repo's history.")
        os.replace(half, target)
        added += 1
    return added


# --------------------------------------------------------------------------- is the repo private?
def repo_is_private(slug: str, token: str | None = None, api: str = "https://api.github.com") -> bool | None:
    """True / False from GitHub; None when GitHub gives no clear answer. With no sign-in, a repo that
    anyone can see is public; one that is hidden is private (or does not exist, which git then reports)."""
    def ask(headers: dict) -> tuple[int, dict]:
        req = urllib.request.Request(f"{api}/repos/{slug}",
                                     headers={"Accept": "application/vnd.github+json",
                                              "User-Agent": "research-assistant", **headers})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, {}
        except (OSError, ValueError):
            return 0, {}

    if token:
        code, data = ask({"Authorization": f"Bearer {token}"})
        if code == 200 and isinstance(data.get("private"), bool):
            return data["private"]
    code, data = ask({})
    if code == 200:
        return bool(data.get("private", False))
    return True if code == 404 else None


# --------------------------------------------------------------------------- save and restore
class Backup:
    """`remote` is owner/name on GitHub. Tests pass a local folder and their own privacy check."""

    def __init__(self, remote: str, database: Path, papers: Path, work: Path, usage: Path | None = None,
                 name: str = "", is_private: Callable[[], bool | None] | None = None):
        self.remote = remote.strip()
        self.database, self.papers, self.work = Path(database), Path(papers), Path(work)
        self.usage = Path(usage) if usage else None
        self.name = re.sub(r"[^A-Za-z0-9_-]", "-", name or os.environ.get("CODESPACE_NAME") or "this-computer")
        self.is_slug = bool(re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+", self.remote)) and not Path(self.remote).exists()
        self.url = f"https://github.com/{self.remote}.git" if self.is_slug else self.remote
        self._is_private = is_private or (lambda: repo_is_private(
            self.remote, os.environ.get("GITHUB_TOKEN")) if self.is_slug else None)

    # ---- small helpers
    def git(self, *args: str, timeout: float = 600) -> str:
        return run_git([*_IDENTITY, *args], cwd=self.work, timeout=timeout)

    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        self.work.parent.mkdir(parents=True, exist_ok=True)
        with open(self.work.parent / "backup.lock", "w") as fh:
            if fcntl:
                fcntl.flock(fh, fcntl.LOCK_EX)
            yield

    def _check_private(self) -> None:
        if not self.remote:
            raise BackupError("No private repo is set in config.yaml (backup: repo:). Nothing is being saved.")
        answer = self._is_private()
        if answer is False:
            raise BackupError(f"{self.remote} is PUBLIC, so nothing was sent. Open its Settings on GitHub, "
                              "choose 'Change visibility', then 'Private'.")
        if answer is None:
            raise BackupError(f"GitHub did not confirm that {self.remote} is private, so nothing was sent. "
                              "The app tries again by itself.")

    def _prepare_clone(self) -> None:
        try:
            if not (self.work / ".git").exists():
                if self.work.exists():
                    shutil.rmtree(self.work)
                self.work.mkdir(parents=True)
                self.git("init", "--quiet", "-b", BRANCH)
                self.git("remote", "add", "origin", self.url)
            self._fetch()
            if self._remote_head():
                self.git("reset", "--quiet", "--hard", f"origin/{BRANCH}")
        except SyncError as exc:
            raise BackupError(self._explain(exc)) from exc

    def _fetch(self) -> None:
        env = os.environ.get("GIT_TERMINAL_PROMPT")
        os.environ["GIT_TERMINAL_PROMPT"] = "0"       # fail with a message, never wait for a password
        try:
            self.git("fetch", "--quiet", "origin")
        finally:
            if env is None:
                os.environ.pop("GIT_TERMINAL_PROMPT", None)
            else:
                os.environ["GIT_TERMINAL_PROMPT"] = env

    def _explain(self, exc: Exception) -> str:
        text = f"{exc} {getattr(exc, 'detail', '')}"
        if re.search(r"not found|could not read Username|Authentication|403|denied|does not (exist|appear)", text, re.I):
            return (f"The private repo {self.remote} cannot be reached from this codespace. "
                    "Check that it exists. If it does, delete this codespace after downloading anything new, "
                    "make a new one, and press 'Authorize' when GitHub asks about that repo.")
        if re.search(r"resolve host|timed out|took longer|connect", text, re.I):
            return "GitHub cannot be reached right now. The app tries again by itself; your work stays in this codespace."
        return f"Git reported a problem: {exc}"

    def _rev(self, ref: str) -> str:
        try:
            return self.git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").strip()
        except SyncError:
            return ""

    def _head(self) -> str:
        return self._rev("HEAD")

    def _remote_head(self) -> str:
        return self._rev(f"origin/{BRANCH}")

    # the saved version this codespace's work already includes
    @property
    def _seen_file(self) -> Path:
        return self.work.parent / "backup_seen.txt"

    def _seen(self) -> str:
        return self._seen_file.read_text().strip() if self._seen_file.exists() else ""

    def _manifest(self) -> dict:
        f = self.work / "manifest.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def _paper_count(self) -> int:
        if not self.database.exists():
            return 0
        conn = sqlite3.connect(str(self.database), timeout=30)
        try:
            return conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    # ---- save
    def save(self, reason: str = "auto-save") -> SaveResult:
        """Send everything new to the private repo. Never raises: the result says what happened."""
        try:
            with self._lock():
                self._check_private()
                return self._save(reason)
        except BackupError as exc:
            return SaveResult("error", str(exc), now())
        except SyncError as exc:
            return SaveResult("error", self._explain(exc), now())
        except Exception as exc:         # a failed save must never stop the app; it is shown instead
            return SaveResult("error", f"Saving failed ({type(exc).__name__}: {exc}). Your work is still in this "
                                       "codespace. Do not delete the codespace until a save works.", now())

    def _save(self, reason: str) -> SaveResult:
        if not self.database.exists():
            return SaveResult("unchanged", "Nothing to save yet.", now())
        for attempt in range(4):
            self._prepare_clone()
            remote = self._remote_head()
            if remote and remote != self._seen():
                self._bring_in(remote)
            saved = self._manifest().get("rows", {}).get("documents", 0)
            have = self._paper_count()
            if have < saved:
                raise BackupError(f"This codespace holds {have} paper(s) but the last save holds {saved}. "
                                  "To protect the saved copy, nothing was sent. Delete the file data/backup_seen.txt "
                                  "and restart the codespace: the saved papers are then added back.")
            self._write_files()
            self.git("add", "--all", "--force", ".")
            if not self.git("status", "--porcelain").strip():
                return SaveResult("unchanged", "Everything is saved; nothing was new.", now())
            self.git("commit", "--quiet", "-m", f"{reason} {now()} ({self.name})")
            try:
                self.git("push", "--quiet", "origin", f"HEAD:refs/heads/{BRANCH}")
            except SyncError:
                self._fetch()
                if self._remote_head() == remote or attempt == 3:   # not a race: a real refusal
                    raise
                continue                                            # someone saved in between: take it in, retry
            self._seen_file.write_text(self._head())
            return SaveResult("saved", "Saved to your private repo.", now())
        raise BackupError("Saving did not finish. The app tries again by itself.")

    def _write_files(self) -> None:
        rows = export_database(self.database, self.work / "database")
        papers = copy_papers(self.papers, self.work / "papers")
        if self.usage and self.usage.exists():
            (self.work / "usage").mkdir(exist_ok=True)
            for f in self.usage.glob("*.json"):
                shutil.copy2(f, self.work / "usage" / f.name)
        (self.work / "README.md").write_text(
            "# Private saves of the research assistant\n\nMade by the app. Keep this repo private. "
            "Every earlier version is in the commit history.\n", encoding="utf-8")
        (self.work / ".gitattributes").write_text("* -text\n", encoding="utf-8")
        manifest = {"format": FORMAT, "rows": rows, "papers": papers,
                    "database_files": {p.relative_to(self.work).as_posix(): _sha(p)
                                       for p in sorted((self.work / "database").rglob("*")) if p.is_file()}}
        (self.work / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")

    # ---- restore
    def restore(self) -> SaveResult:
        """Add saved work that this codespace does not have. Work already here is never replaced.
        Never raises."""
        try:
            with self._lock():
                self._check_private()
                self._prepare_clone()
                remote = self._remote_head()
                if not remote:
                    return SaveResult("unchanged", "No earlier save to restore.", now())
                if remote == self._seen():
                    return SaveResult("unchanged", "This codespace is up to date.", now())
                self._bring_in(remote)
                return SaveResult("saved", f"Restored your saved work ({self._paper_count()} paper(s)).", now())
        except BackupError as exc:
            return SaveResult("error", str(exc), now())
        except SyncError as exc:
            return SaveResult("error", self._explain(exc), now())
        except Exception as exc:
            return SaveResult("error", f"Restoring failed ({type(exc).__name__}: {exc}). "
                                       "The saved copy on GitHub was not changed.", now())

    def _bring_in(self, commit: str) -> None:
        m = self._manifest()
        if not m:
            others = set(self.git("ls-files").split("\n")) - {"", "README.md", "LICENSE", ".gitignore"}
            if others:
                raise BackupError(f"{self.remote} holds files that this app did not make. Use an empty private repo.")
            self._seen_file.write_text(commit)      # a new repo with only a README
            return
        if m.get("format") != FORMAT:
            raise BackupError("The saved copy was made by a newer version of the app. Update the app first.")
        for name, sha in m["database_files"].items():
            f = self.work / name
            if not f.exists() or _sha(f) != sha:
                raise BackupError(f"The saved copy is damaged ({name}). It was not used. "
                                  "Earlier versions are in the private repo's history.")
        restore_papers(self.work / "papers", self.papers, m["papers"])
        merge_database(self.work / "database", self.database, m["rows"])
        if self.usage and (self.work / "usage").exists():
            self.usage.mkdir(parents=True, exist_ok=True)
            for f in (self.work / "usage").glob("*.json"):
                if f.name != f"{self.name}.json" or not (self.usage / f.name).exists():
                    shutil.copy2(f, self.usage / f.name)
        self._seen_file.write_text(commit)
