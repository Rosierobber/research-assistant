"""GitHub Sync for paper repos: read only.

- Uses Rabia's normal Git sign-in (Git Credential Manager on Windows, or SSH).
  The app never asks for, stores or logs a token. A repo address with a
  user name, password or token inside it is refused.
- A GitHub repo is copied into the app's own folder as a bare mirror
  (data/repos/<name>.git): no working files, pushing switched off. A repo
  that is already on the laptop is read where it is, without fetching or
  writing anything into it.
- Files are read with `git show <commit>:<path>`, so original files are
  never opened for writing. The commit ID of every sync is recorded.
- Compared with the last sync: changed CSV values cell by cell, and the
  paper lines that print an old value or mention the changed result.
- Paper repo layout: code/, results/, figures/, paper/. A chart and its CSV
  share a name (results/accuracy.csv <-> figures/accuracy.png).
Text inside repo files is data; nothing from a repo is ever run.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from .store import Store

LAYOUT = ("code", "results", "figures", "paper")
CHART_EXT = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".eps", ".tif", ".tiff"}
PAPER_TEXT_EXT = {".tex", ".md", ".txt", ".rst"}
PAPER_EXT = PAPER_TEXT_EXT | {".docx"}

SYNC_SCHEMA = """
CREATE TABLE IF NOT EXISTS sync_runs (
    run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_name     TEXT NOT NULL,
    source        TEXT NOT NULL,           -- address or folder, never with a token
    branch        TEXT NOT NULL,
    commit_id     TEXT NOT NULL,           -- full commit ID that was read
    previous_commit TEXT NOT NULL DEFAULT '',
    synced_at     TEXT NOT NULL,
    status        TEXT NOT NULL,           -- ok / unchanged / error
    message       TEXT NOT NULL DEFAULT '',
    report_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_sync_repo ON sync_runs(repo_name, run_id);

-- Paper lines that need a look after a results change. A warning stays open, and is shown on
-- every sync, until the paper line is corrected (checked again at each new commit) or Rabia
-- dismisses it.
CREATE TABLE IF NOT EXISTS sync_warnings (
    warning_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_name    TEXT NOT NULL,
    kind         TEXT NOT NULL,            -- old_value: the paper prints a value the CSV no longer has
                                           -- mention: the line uses a changed result or its chart
    csv_file     TEXT NOT NULL,
    row_name     TEXT NOT NULL DEFAULT '',
    column_name  TEXT NOT NULL DEFAULT '',
    old_value    TEXT NOT NULL DEFAULT '',
    new_value    TEXT NOT NULL DEFAULT '',
    paper_file   TEXT NOT NULL,
    line_text    TEXT NOT NULL,            -- the line when the warning was made
    reason       TEXT NOT NULL,
    first_commit TEXT NOT NULL,
    last_checked_commit TEXT NOT NULL,
    current_lines TEXT NOT NULL DEFAULT '[]',   -- [[line number, text], ...] at the last check
    status       TEXT NOT NULL DEFAULT 'open',  -- open / corrected / dismissed
    created_at   TEXT NOT NULL,
    closed_at    TEXT NOT NULL DEFAULT '',
    close_note   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_warn_repo ON sync_warnings(repo_name, status);
"""


class SyncError(RuntimeError):
    """Sync could not run. The message says why in plain words."""
    detail: str = ""          # everything git printed (sign-ins removed)


# --------------------------------------------------------------------------- safety checks
def check_source(source: str) -> str:
    """Refuse a repo address that carries a sign-in (user:password@, token@, ?access_token=)."""
    s = source.strip()
    if not s:
        raise SyncError("The repo address is empty.")
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", s):
        u = urlparse(s)
        if u.password or (u.username and u.scheme in ("http", "https")):
            raise SyncError("This repo address has a user name, password or token inside it. "
                            "Use the plain address (https://github.com/<user>/<repo>.git); "
                            "Git will use your normal sign-in. Nothing was saved.")
        if re.search(r"(token|access_token|password|secret)=", u.query or "", re.IGNORECASE):
            raise SyncError("This repo address has a token inside it. Use the plain address. Nothing was saved.")
        if u.scheme not in ("https", "ssh", "file", "git"):
            raise SyncError(f"Unsupported address type {u.scheme!r}.")
    return s


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"        # git status etc. must not write into the repo
    env.pop("GIT_TRACE", None)
    return env


# settings that make git run programs from a repo's own config are switched off
_SAFE = ["-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.devnull, "-c", "protocol.ext.allow=never"]


def run_git(args: list[str], cwd: Path | None = None, binary: bool = False, timeout: float = 300) -> Any:
    try:
        proc = subprocess.run(["git", *_SAFE, *args], cwd=str(cwd) if cwd else None, env=_git_env(),
                              capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise SyncError("Git is not installed (on Windows: Git for Windows).") from exc
    except subprocess.TimeoutExpired as exc:
        raise SyncError(f"Git took longer than {timeout:.0f} s.") from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        err = re.sub(r"(https?://)[^/@\s]+@", r"\1", err)   # never show a sign-in from a message
        words = [a for k, a in enumerate(args) if a != "-c" and (k == 0 or args[k - 1] != "-c")]
        error = SyncError(f"git {words[0] if words else ''} failed: {err.splitlines()[-1] if err else proc.returncode}")
        error.detail = err
        raise error
    return proc.stdout if binary else proc.stdout.decode("utf-8", "replace")


# --------------------------------------------------------------------------- reading a repo
@dataclass
class RepoSettings:
    name: str
    source: str                 # GitHub address, or a folder on this computer
    branch: str = ""            # empty: the repo's default branch

    @property
    def is_folder(self) -> bool:
        return not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", self.source) and not re.match(r"^[\w.-]+@[\w.-]+:", self.source)


class RepoReader:
    """Reads files at a commit. Never checks out, never writes into a folder repo."""

    def __init__(self, repo: RepoSettings, cache_dir: Path):
        self.repo = repo
        self.cache_dir = Path(cache_dir)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", repo.name):
            raise SyncError(f"Repo name {repo.name!r} may use only letters, digits, - _ and .")
        check_source(repo.source)
        self.git_dir: Path

    def update(self) -> tuple[str, str]:
        """Fetch (GitHub) or look (folder). Returns (commit ID, branch)."""
        if self.repo.is_folder:
            folder = Path(self.repo.source)
            if not folder.exists():
                raise SyncError(f"Folder not found: {folder}")
            top = run_git(["rev-parse", "--absolute-git-dir"], cwd=folder).strip()
            self.git_dir = Path(top)
        else:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            mirror = self.cache_dir / f"{self.repo.name}.git"
            if not mirror.exists():
                run_git(["clone", "--mirror", "--quiet", self.repo.source, str(mirror)])
                run_git(["--git-dir", str(mirror), "config", "remote.origin.pushurl", "PUSH-DISABLED-READ-ONLY"])
            else:
                run_git(["--git-dir", str(mirror), "remote", "update", "--prune"])
            self.git_dir = mirror
        branch = self.repo.branch or self._default_branch()
        try:
            commit = self.git(["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}^{{commit}}"]).strip()
        except SyncError:
            commit = ""
        if not commit:
            raise SyncError(f"Branch {branch!r} not found in {self.repo.name}.")
        return commit, branch

    def _default_branch(self) -> str:
        head = self.git(["symbolic-ref", "--quiet", "HEAD"]).strip()
        return head.removeprefix("refs/heads/") if head else "main"

    def git(self, args: list[str], binary: bool = False) -> Any:
        return run_git(["--git-dir", str(self.git_dir), *args], binary=binary)

    def has_commit(self, commit: str) -> bool:
        if not commit:
            return False
        try:
            self.git(["cat-file", "-e", f"{commit}^{{commit}}"])
            return True
        except SyncError:
            return False

    def files(self, commit: str) -> list[str]:
        out = self.git(["ls-tree", "-r", "--name-only", "-z", commit])
        return [f for f in out.split("\0") if f]

    def read(self, commit: str, path: str) -> bytes:
        return self.git(["show", f"{commit}:{path}"], binary=True)

    def changed(self, old: str, new: str) -> list[tuple[str, str, str]]:
        """(status, old path, new path) for files that differ. Status A/M/D/R."""
        out = self.git(["diff", "--name-status", "-z", "-M", old, new])
        parts = [p for p in out.split("\0") if p]
        res, i = [], 0
        while i < len(parts):
            st = parts[i][0]
            if st in "RC":
                res.append((st, parts[i + 1], parts[i + 2]))
                i += 3
            else:
                res.append((st, parts[i + 1], parts[i + 1]))
                i += 2
        return res

    def uncommitted_note(self) -> str:
        """Folder repos only: say if there are changes that are not committed (they are not read)."""
        if not self.repo.is_folder:
            return ""
        out = run_git(["status", "--porcelain", "--untracked-files=no"], cwd=Path(self.repo.source))
        n = len([l for l in out.splitlines() if l.strip()])
        return f"{n} file(s) have changes that are not committed; sync reads only the last commit." if n else ""


# --------------------------------------------------------------------------- CSV comparison
@dataclass
class CellChange:
    file: str
    row: str          # the row's name (first column) or its row number
    column: str
    old: str
    new: str


@dataclass
class CsvDiff:
    file: str
    status: str                        # changed / added / removed / unreadable
    cells: list[CellChange] = field(default_factory=list)
    rows_added: list[str] = field(default_factory=list)
    rows_removed: list[str] = field(default_factory=list)
    columns_added: list[str] = field(default_factory=list)
    columns_removed: list[str] = field(default_factory=list)
    note: str = ""


def parse_csv(data: bytes) -> tuple[list[str], list[list[str]]]:
    text = data.decode("utf-8-sig", "replace")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def _row_keys(rows: list[list[str]], header: list[str]) -> list[str]:
    """Name rows by their first column if it is unique and not all numbers, else by row number."""
    first = [r[0].strip() if r else "" for r in rows]
    unique = len(set(first)) == len(first) and all(first)
    numeric = all(_to_float(v) is not None for v in first) if first else True
    if unique and not numeric:
        return first
    return [f"row {i}" for i in range(1, len(rows) + 1)]


def _same_value(a: str, b: str) -> bool:
    if a.strip() == b.strip():
        return True
    fa, fb = _to_float(a), _to_float(b)
    return fa is not None and fb is not None and fa == fb


def diff_csv(path: str, old: bytes | None, new: bytes | None) -> CsvDiff:
    if old is None and new is None:
        return CsvDiff(path, "unreadable")
    if old is None:
        return CsvDiff(path, "added")
    if new is None:
        return CsvDiff(path, "removed")
    try:
        oh, orows = parse_csv(old)
        nh, nrows = parse_csv(new)
    except Exception as exc:  # a broken file is reported, never fatal
        return CsvDiff(path, "unreadable", note=str(exc))
    d = CsvDiff(path, "changed")
    d.columns_added = [c for c in nh if c not in oh]
    d.columns_removed = [c for c in oh if c not in nh]
    ok, nk = _row_keys(orows, oh), _row_keys(nrows, nh)
    if any(k.startswith("row ") for k in ok[:1] + nk[:1]):   # name rows the same way in both versions
        ok = [f"row {i}" for i in range(1, len(orows) + 1)]
        nk = [f"row {i}" for i in range(1, len(nrows) + 1)]
    omap, nmap = dict(zip(ok, orows)), dict(zip(nk, nrows))
    d.rows_added = [k for k in nk if k not in omap]
    d.rows_removed = [k for k in ok if k not in nmap]
    shared = [c for c in nh if c in oh]
    for key in nk:
        if key not in omap:
            continue
        orow, nrow = omap[key], nmap[key]
        for col in shared:
            oi, ni = oh.index(col), nh.index(col)
            ov = orow[oi] if oi < len(orow) else ""
            nv = nrow[ni] if ni < len(nrow) else ""
            if not _same_value(ov, nv):
                d.cells.append(CellChange(path, key, col, ov.strip(), nv.strip()))
    if not (d.cells or d.rows_added or d.rows_removed or d.columns_added or d.columns_removed):
        d.note = "file changed, but no value changed (layout or spacing only)"
    return d


# --------------------------------------------------------------------------- paper lines
@dataclass
class PaperLine:
    file: str
    line: int               # line number (.tex/.md/.txt) or paragraph number (.docx)
    text: str
    reasons: list[str] = field(default_factory=list)
    hits: list[dict] = field(default_factory=list)   # the same reasons, structured (kept as warnings)


_NUM = re.compile(r"(?<![A-Za-z0-9.])-?\d+(?:,\d{3})*(?:\.\d+)?")


def _to_float(v: str) -> float | None:
    s = v.strip().replace("\u2212", "-").replace(",", "").rstrip("%").strip()
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def _significant(v: str) -> int:
    digits = re.sub(r"[^0-9]", "", v).lstrip("0")
    return len(digits)


def value_forms_in_line(value: str, line: str) -> str:
    """How `value` appears in `line`, or '' if it does not.
    Exact, rounded to the printed decimals, or as a percentage (x100). Short integers
    (one digit) are not matched, they occur everywhere."""
    f = _to_float(value)
    if f is None:
        v = value.strip()
        return "text" if len(v) >= 3 and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", line) else ""
    if _significant(value) < 2:
        return ""
    for m in _NUM.finditer(line):
        printed = m.group(0)
        p = _to_float(printed)
        if p is None:
            continue
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        is_pct = line[m.end():m.end() + 3].lstrip().startswith(("%", "\\%")) or "percent" in line[m.end():m.end() + 9]
        if p == f:
            return "exact"
        if decimals >= 1 and round(f, decimals) == p:
            return f"rounded ({printed})"
        if is_pct or decimals >= 1:
            if round(f * 100, decimals) == p:
                return f"as a percentage ({printed}%)"
    return ""


def paper_lines(name: str, data: bytes) -> list[tuple[int, str]]:
    ext = PurePosixPath(name).suffix.lower()
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                xml = z.read("word/document.xml").decode("utf-8", "replace")
        except Exception:
            return []
        paras = re.findall(r"<w:p[ >].*?</w:p>", xml, re.DOTALL)
        out = []
        for i, p in enumerate(paras, 1):
            text = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))
            if text.strip():
                out.append((i, text))
        return out
    text = data.decode("utf-8", "replace")
    return [(i, l) for i, l in enumerate(text.splitlines(), 1)]


_REF = re.compile(r"\\(?:ref|autoref|cref|Cref|pageref|eqref)\{([^}]*)\}")


def figure_labels(lines: list[tuple[int, str]]) -> dict[str, set[str]]:
    """LaTeX: for each chart file stem used in a figure, the figure's \\label names."""
    out: dict[str, set[str]] = {}
    inside, stems, labels = False, set(), set()
    for _, text in lines:
        if re.search(r"\\begin\{(figure|wrapfigure|subfigure)\*?\}", text):
            inside, stems, labels = True, set(), set()
        if inside:
            for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", text):
                stems.add(PurePosixPath(m.group(1).strip()).stem.lower() or m.group(1).strip().lower())
            for m in re.finditer(r"\\label\{([^}]*)\}", text):
                labels.add(m.group(1).strip())
        if inside and re.search(r"\\end\{(figure|wrapfigure|subfigure)\*?\}", text):
            for st in stems:
                out.setdefault(st, set()).update(labels)
            inside = False
    return out


def _names_file(name: str, text: str) -> bool:
    """`name` used as a file name or path part (figures/accuracy, accuracy.csv, {accuracy}),
    not as an ordinary word in a sentence."""
    n = re.escape(name)
    return bool(re.search(rf"(?:(?<=[/{{\\])|(?<![\w-])){n}(?:\.[A-Za-z0-9]{{2,5}})(?![\w-])", text)
                or re.search(rf"(?<=[/{{]){n}(?=[}}/.\s]|$)", text))


def affected_lines(reader: RepoReader, commit: str, files: list[str], diffs: list[CsvDiff],
                   pairs: dict[str, list[str]]) -> list[PaperLine]:
    papers = [f for f in files if f.split("/")[0] == "paper" and PurePosixPath(f).suffix.lower() in PAPER_EXT]
    found: dict[tuple[str, int], PaperLine] = {}

    def add(f: str, n: int, text: str, reason: str, hit: dict) -> None:
        pl = found.setdefault((f, n), PaperLine(f, n, text.strip()))
        if reason not in pl.reasons:
            pl.reasons.append(reason)
            pl.hits.append(hit)

    for f in papers:
        try:
            lines = paper_lines(f, reader.read(commit, f))
        except SyncError:
            continue
        labels = figure_labels(lines) if f.lower().endswith(".tex") else {}
        for d in diffs:
            if d.status == "unreadable":
                continue
            stem = PurePosixPath(d.file).stem
            charts = pairs.get(d.file, [])
            names = {stem, *(PurePosixPath(c).stem for c in charts)}
            fig_labels = set().union(*(labels.get(n.lower(), set()) for n in names)) if labels else set()
            for n, text in lines:
                for nm in sorted(names):
                    if _names_file(nm, text):
                        add(f, n, text, f"uses {nm} ({d.file} {d.status})",
                            {"kind": "mention", "csv_file": d.file, "reason": f"uses {nm} ({d.file} {d.status})"})
                        break
                for m in _REF.finditer(text):
                    if m.group(1).strip() in fig_labels:
                        why = f"refers to the figure {m.group(1).strip()}, the chart of {d.file} ({d.status})"
                        add(f, n, text, why, {"kind": "mention", "csv_file": d.file, "reason": why})
                for c in d.cells:
                    how = value_forms_in_line(c.old, text)
                    if how:
                        still = value_forms_in_line(c.new, text)
                        why = (f"prints old value {c.old} of {c.file} [{c.row}, {c.column}] {how}; "
                               f"new value {c.new}" + (" (new value also in this line)" if still else ""))
                        add(f, n, text, why, {"kind": "old_value", "csv_file": c.file, "row": c.row,
                                              "column": c.column, "old": c.old, "new": c.new, "reason": why})
    return sorted(found.values(), key=lambda p: (p.file, p.line))


# --------------------------------------------------------------------------- layout
def layout_report(files: list[str]) -> dict[str, Any]:
    tops = {f.split("/")[0] for f in files if "/" in f}
    csvs = [f for f in files if f.startswith("results/") and f.lower().endswith(".csv")]
    charts = [f for f in files if f.startswith("figures/") and PurePosixPath(f).suffix.lower() in CHART_EXT]
    by_stem: dict[str, list[str]] = {}
    for c in charts:
        by_stem.setdefault(PurePosixPath(c).stem.lower(), []).append(c)
    csv_stems = {PurePosixPath(c).stem.lower() for c in csvs}
    pairs = {c: by_stem.get(PurePosixPath(c).stem.lower(), []) for c in csvs}
    return {
        "missing_folders": [d for d in LAYOUT if d not in tops],
        "csv_files": csvs,
        "chart_files": charts,
        "pairs": pairs,
        "csv_without_chart": [c for c in csvs if not pairs[c]],
        "chart_without_csv": [c for c in charts if PurePosixPath(c).stem.lower() not in csv_stems],
    }


# --------------------------------------------------------------------------- one sync
@dataclass
class SyncReport:
    repo_name: str
    status: str                    # ok / unchanged / first / error
    commit_id: str = ""
    previous_commit: str = ""
    branch: str = ""
    message: str = ""
    layout: dict[str, Any] = field(default_factory=dict)
    csv_changes: list[CsvDiff] = field(default_factory=list)
    paper_lines: list[PaperLine] = field(default_factory=list)
    other_changes: list[str] = field(default_factory=list)
    open_warnings: list[dict] = field(default_factory=list)     # every warning still open, old and new
    closed_warnings: list[dict] = field(default_factory=list)   # closed by this sync (paper corrected)

    def render(self) -> str:
        out = [f"[{self.status}] {self.repo_name} branch {self.branch or '?'} commit {self.commit_id or '-'}"]
        if self.previous_commit:
            out.append(f"  compared with the last sync: {self.previous_commit}")
        if self.message:
            out.append(f"  {self.message}")
        lay = self.layout or {}
        if lay.get("missing_folders"):
            out.append(f"  folders missing from the usual layout: {', '.join(lay['missing_folders'])}")
        if lay.get("csv_without_chart"):
            out.append(f"  CSV with no chart of the same name: {', '.join(lay['csv_without_chart'])}")
        if lay.get("chart_without_csv"):
            out.append(f"  chart with no CSV of the same name: {', '.join(lay['chart_without_csv'])}")
        for d in self.csv_changes:
            out.append(f"  {d.file}: {d.status}" + (f" ({d.note})" if d.note else ""))
            for c in d.cells:
                out.append(f"    [{c.row}, {c.column}] {c.old} -> {c.new}")
            for label, items in (("rows added", d.rows_added), ("rows removed", d.rows_removed),
                                 ("columns added", d.columns_added), ("columns removed", d.columns_removed)):
                if items:
                    out.append(f"    {label}: {', '.join(items)}")
        if self.paper_lines:
            out.append("  paper lines to check:")
            for p in self.paper_lines:
                out.append(f"    {p.file} line {p.line}: {p.text}")
                for r in p.reasons:
                    out.append(f"      - {r}")
        elif self.csv_changes:
            out.append("  no paper line prints a changed value or names a changed result")
        if self.other_changes:
            out.append(f"  other changed files: {', '.join(self.other_changes)}")
        if self.open_warnings:
            out.append(f"  OPEN WARNINGS ({len(self.open_warnings)}), shown on every sync until the paper is "
                       "corrected or you dismiss them (sync --dismiss <number>):")
            for w in self.open_warnings:
                where = "; ".join(f"line {n}: {t}" for n, t in w["current_lines"]) or w["line_text"]
                out.append(f"    #{w['warning_id']} {w['paper_file']} {where}")
                out.append(f"      - {w['reason']} (since commit {w['first_commit'][:12]})")
        for w in self.closed_warnings:
            out.append(f"  closed #{w['warning_id']} {w['paper_file']}: {w['close_note']}")
        return "\n".join(out)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def last_sync(store: Store, repo_name: str) -> dict | None:
    store.conn.executescript(SYNC_SCHEMA)
    row = store.conn.execute(
        "SELECT * FROM sync_runs WHERE repo_name = ? AND status IN ('ok','first','unchanged') "
        "ORDER BY run_id DESC LIMIT 1", (repo_name,)).fetchone()
    return dict(row) if row else None


def sync_repo(store: Store, repo: RepoSettings, cache_dir: Path) -> SyncReport:
    store.conn.executescript(SYNC_SCHEMA)
    report = SyncReport(repo.name, "error")
    source_for_record = repo.source
    try:
        reader = RepoReader(repo, cache_dir)
        commit, branch = reader.update()
        report.commit_id, report.branch = commit, branch
        files = reader.files(commit)
        report.layout = layout_report(files)
        prev = last_sync(store, repo.name)
        prev_commit = prev["commit_id"] if prev else ""
        notes = [n for n in [reader.uncommitted_note()] if n]
        if prev_commit == commit:
            report.status = "unchanged"
            report.previous_commit = prev_commit
            notes.insert(0, "No new commit since the last sync.")
        elif prev_commit and not reader.has_commit(prev_commit):
            report.status = "ok"
            notes.insert(0, f"The last synced commit {prev_commit} is no longer in the repo (history was "
                            "rewritten), so every CSV is listed as new.")
            report.csv_changes = [CsvDiff(f, "added") for f in report.layout["csv_files"]]
            report.paper_lines = affected_lines(reader, commit, files, report.csv_changes,
                                                report.layout["pairs"])
        elif not prev_commit:
            report.status = "first"
            notes.insert(0, f"First sync: {len(report.layout['csv_files'])} CSV file(s) recorded at this commit.")
        else:
            report.status = "ok"
            report.previous_commit = prev_commit
            for st, old_path, new_path in reader.changed(prev_commit, commit):
                if new_path.startswith("results/") and new_path.lower().endswith(".csv") or \
                        old_path.startswith("results/") and old_path.lower().endswith(".csv"):
                    old = reader.read(prev_commit, old_path) if st != "A" else None
                    new = reader.read(commit, new_path) if st != "D" else None
                    report.csv_changes.append(diff_csv(new_path, old, new))
                else:
                    what = {"A": "added", "D": "removed", "R": "renamed"}.get(st, "changed")
                    report.other_changes.append(f"{new_path} ({what})")
            report.paper_lines = affected_lines(reader, commit, files, report.csv_changes,
                                                report.layout["pairs"])
        if report.paper_lines:
            _add_warnings(store, repo.name, commit, report.paper_lines)
        report.closed_warnings = recheck_warnings(store, reader, repo.name, commit)
        report.open_warnings = _warning_rows(store, repo.name)
        report.message = " ".join(notes)
    except SyncError as exc:
        report.status = "error"
        report.message = str(exc)
        if "token inside" in str(exc) or "password or token" in str(exc):
            source_for_record = "(refused address, not stored)"
    with store.conn:
        store.conn.execute(
            "INSERT INTO sync_runs(repo_name, source, branch, commit_id, previous_commit, synced_at, status, "
            "message, report_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (repo.name, source_for_record, report.branch, report.commit_id, report.previous_commit, _now(),
             report.status, report.message, json.dumps(asdict(report))))
    return report


# --------------------------------------------------------------------------- warnings that stay open
def _warning_rows(store: Store, repo_name: str, status: str = "open") -> list[dict]:
    rows = store.conn.execute("SELECT * FROM sync_warnings WHERE repo_name = ? AND status = ? ORDER BY warning_id",
                              (repo_name, status)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["current_lines"] = json.loads(d["current_lines"])
        out.append(d)
    return out


def _add_warnings(store: Store, repo_name: str, commit: str, lines: list[PaperLine]) -> None:
    """Save new warnings; one that is already open (same result cell or same line) is not repeated."""
    for pl in lines:
        for h in pl.hits:
            if h["kind"] == "old_value":
                same = store.conn.execute(
                    "SELECT 1 FROM sync_warnings WHERE repo_name=? AND kind='old_value' AND status='open' "
                    "AND csv_file=? AND row_name=? AND column_name=? AND old_value=? AND paper_file=?",
                    (repo_name, h["csv_file"], h["row"], h["column"], h["old"], pl.file)).fetchone()
            else:
                same = store.conn.execute(
                    "SELECT 1 FROM sync_warnings WHERE repo_name=? AND kind='mention' AND status='open' "
                    "AND csv_file=? AND paper_file=? AND line_text=?",
                    (repo_name, h["csv_file"], pl.file, pl.text)).fetchone()
            if same:
                continue
            store.conn.execute(
                "INSERT INTO sync_warnings(repo_name, kind, csv_file, row_name, column_name, old_value, new_value, "
                "paper_file, line_text, reason, first_commit, last_checked_commit, current_lines, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (repo_name, h["kind"], h["csv_file"], h.get("row", ""), h.get("column", ""), h.get("old", ""),
                 h.get("new", ""), pl.file, pl.text, h["reason"], commit, commit,
                 json.dumps([[pl.line, pl.text]]), _now()))
    store.conn.commit()


def _csv_value(reader: RepoReader, commit: str, csv_file: str, row: str, column: str) -> str | None:
    try:
        header, rows = parse_csv(reader.read(commit, csv_file))
    except (SyncError, Exception):
        return None
    if column not in header:
        return None
    keys = _row_keys(rows, header)
    if row.startswith("row ") and not any(k == row for k in keys):
        keys = [f"row {i}" for i in range(1, len(rows) + 1)]
    for k, r in zip(keys, rows):
        if k == row:
            i = header.index(column)
            return r[i].strip() if i < len(r) else ""
    return None


def recheck_warnings(store: Store, reader: RepoReader, repo_name: str, commit: str) -> list[dict]:
    """Look at every open warning again at `commit`. A warning closes when the paper no longer prints
    the old value (or, for a mention, when that line was edited or removed), or when the CSV holds the
    old value again. Returns the warnings closed now."""
    closed = []
    files = set(reader.files(commit))
    cache: dict[str, list[tuple[int, str]]] = {}
    for w in _warning_rows(store, repo_name):
        note = ""
        current: list[list] = []
        if w["paper_file"] not in files:
            note = f"{w['paper_file']} is no longer in the repo"
        else:
            if w["paper_file"] not in cache:
                cache[w["paper_file"]] = paper_lines(w["paper_file"], reader.read(commit, w["paper_file"]))
            lines = cache[w["paper_file"]]
            if w["kind"] == "old_value":
                current = [[n, t.strip()] for n, t in lines if value_forms_in_line(w["old_value"], t)]
                now = _csv_value(reader, commit, w["csv_file"], w["row_name"], w["column_name"])
                if now is not None and _same_value(now, w["old_value"]):
                    note = f"{w['csv_file']} [{w['row_name']}, {w['column_name']}] is back to {w['old_value']}"
                elif not current:
                    note = f"the paper no longer prints {w['old_value']} (corrected at commit {commit[:12]})"
            else:
                current = [[n, t.strip()] for n, t in lines if t.strip() == w["line_text"]]
                if not current:
                    note = f"the line was edited or removed at commit {commit[:12]}"
        if note:
            store.conn.execute("UPDATE sync_warnings SET status='corrected', closed_at=?, close_note=?, "
                               "last_checked_commit=?, current_lines='[]' WHERE warning_id=?",
                               (_now(), note, commit, w["warning_id"]))
            w.update(status="corrected", close_note=note)
            closed.append(w)
        else:
            store.conn.execute("UPDATE sync_warnings SET last_checked_commit=?, current_lines=? WHERE warning_id=?",
                               (commit, json.dumps(current), w["warning_id"]))
    store.conn.commit()
    return closed


def dismiss_warning(store: Store, warning_id: int, note: str = "") -> bool:
    """Close a warning by hand. Returns False if there is no open warning with that number."""
    store.conn.executescript(SYNC_SCHEMA)
    cur = store.conn.execute(
        "UPDATE sync_warnings SET status='dismissed', closed_at=?, close_note=? WHERE warning_id=? AND status='open'",
        (_now(), note or "dismissed by you", warning_id))
    store.conn.commit()
    return cur.rowcount == 1


def open_warnings(store: Store, repo_name: str | None = None) -> list[dict]:
    store.conn.executescript(SYNC_SCHEMA)
    names = [repo_name] if repo_name else [r[0] for r in store.conn.execute(
        "SELECT DISTINCT repo_name FROM sync_warnings WHERE status='open'")]
    return [w for n in names for w in _warning_rows(store, n)]


def repos_from_config(settings: dict[str, Any]) -> list[RepoSettings]:
    out = []
    for r in settings.get("repos") or []:
        if not isinstance(r, dict) or not r.get("name") or not (r.get("url") or r.get("folder")):
            raise SyncError("Each repo in config.yaml needs a name and a url (or folder).")
        out.append(RepoSettings(name=str(r["name"]), source=str(r.get("url") or r.get("folder")),
                                branch=str(r.get("branch") or "")))
    return out
