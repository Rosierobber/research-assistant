"""Turn a paper's LaTeX source into an answer key.

The key holds the section headings (in order) and the body paragraphs as
plain words, so the PDF reader's output can be scored against it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_CMDS = ("section", "subsection", "subsubsection")
DROP_ENVS = ("figure", "figure*", "table", "table*", "equation", "equation*", "align", "align*",
             "eqnarray", "eqnarray*", "tabular", "algorithm", "algorithmic", "thebibliography",
             "displaymath", "gather", "gather*", "multline", "multline*", "comment", "lstlisting",
             "verbatim", "tikzpicture", "wrapfigure", "minipage")
MATH_MARK = " \u00a7 "  # stands where math was removed; anchors never cross it


@dataclass
class LatexKey:
    main_file: str
    headings: list[str] = field(default_factory=list)       # e.g. "3.1 Encoder and Decoder Stacks" -> title only
    paragraphs: list[str] = field(default_factory=list)
    words: set[str] = field(default_factory=set)             # every word in the source body (lowercase)
    hyphenated: set[str] = field(default_factory=set)        # compounds written with a hyphen
    source_text: str = ""                                    # plain text of the body, for diagnostics


def _strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


def _read_with_inputs(path: Path, root: Path, depth: int = 0) -> str:
    if depth > 8:
        return ""
    try:
        tex = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    tex = _strip_comments(tex)

    def repl(m: re.Match) -> str:
        name = m.group(2).strip()
        cand = root / name
        if cand.suffix != ".tex":
            cand = cand.with_suffix(".tex") if not (root / name).exists() else cand
        if not cand.exists():
            cand = root / (name + ".tex")
        return _read_with_inputs(cand, root, depth + 1) if cand.exists() else ""

    return re.sub(r"\\(input|include)\s*\{([^}]*)\}", repl, tex)


def find_main_tex(src_dir: Path) -> Path | None:
    candidates = []
    for p in src_dir.rglob("*.tex"):
        try:
            t = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "\\documentclass" in t and "\\begin{document}" in t:
            candidates.append((len(t), p))
    return max(candidates)[1] if candidates else None


def expand_macros(tex: str) -> str:
    """Replace simple user macros without arguments, e.g. \\newcommand{\\climb}{CLIMB},
    so heading titles in the key read like the PDF."""
    macros: dict[str, str] = {}
    pat = re.compile(r"\\(?:newcommand|renewcommand|providecommand|DeclareRobustCommand)\*?\s*"
                     r"\{?\\([A-Za-z]+)\}?\s*\{")
    for m in pat.finditer(tex):
        body, _ = _balanced(tex, m.end() - 1)
        macros[m.group(1)] = body
    for m in re.finditer(r"\\def\s*\\([A-Za-z]+)\s*\{", tex):
        body, _ = _balanced(tex, m.end() - 1)
        macros.setdefault(m.group(1), body)
    if not macros:
        return tex
    out = tex
    for _ in range(3):  # macros that use other macros
        def repl(m: re.Match) -> str:
            name = m.group(1)
            if name not in macros:
                return m.group(0)
            return macros[name].replace("\\xspace", "") + " "
        new = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])(?:\{\})?", repl, out)
        if new == out:
            break
        out = new
    return out


def _balanced(tex: str, start: int) -> tuple[str, int]:
    """tex[start] must be '{'. Returns (inside, index after closing brace)."""
    depth = 0
    for i in range(start, len(tex)):
        c = tex[i]
        if c == "{" and (i == 0 or tex[i - 1] != "\\"):
            depth += 1
        elif c == "}" and tex[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return tex[start + 1:i], i + 1
    return tex[start + 1:], len(tex)


def _plain(tex: str) -> str:
    """Rough LaTeX to plain text."""
    t = tex
    t = re.sub(r"\$\$.*?\$\$", MATH_MARK, t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", MATH_MARK, t, flags=re.S)
    t = re.sub(r"\\\(.*?\\\)", MATH_MARK, t, flags=re.S)
    t = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", MATH_MARK, t, flags=re.S)
    t = re.sub(r"\\(cite[tp]?|citep|citet|ref|eqref|label|autoref|cref|Cref|footnote|url|href)\*?(\[[^\]]*\])*\{[^}]*\}",
               " ", t)
    t = re.sub(r"\\(textbf|textit|emph|textsc|texttt|textrm|mathrm|underline|text)\{", "{", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = t.replace("~", " ").replace("{", "").replace("}", "")
    t = t.replace("``", '"').replace("''", '"').replace("---", " ").replace("--", "-")
    t = re.sub(r"\\.", " ", t)
    return re.sub(r"[ \t]+", " ", t)


def build_key(src_dir: str | Path) -> LatexKey:
    src = Path(src_dir)
    main = find_main_tex(src)
    if main is None:
        raise FileNotFoundError(f"No main .tex file with \\documentclass in {src}")
    tex = _read_with_inputs(main, main.parent)
    tex = expand_macros(tex)
    body_start = tex.find("\\begin{document}")
    body = tex[body_start:] if body_start >= 0 else tex
    end = body.find("\\end{document}")
    if end >= 0:
        body = body[:end]
    key = LatexKey(main_file=str(main))

    # headings, in order
    for m in re.finditer(r"\\(section|subsection|subsubsection)\*?\s*(\[[^\]]*\])?\s*\{", body):
        inside, _ = _balanced(body, m.end() - 1)
        title = re.sub(r"\s+", " ", _plain(inside)).strip()
        if title:
            key.headings.append(title)
    if "\\begin{abstract}" in body:
        key.headings.insert(0, "Abstract")
    if re.search(r"\\bibliography\{|\\begin\{thebibliography\}", body):
        key.headings.append("References")

    # body paragraphs
    work = body
    for env in DROP_ENVS:
        e = re.escape(env)
        work = re.sub(r"\\begin\{" + e + r"\}.*?\\end\{" + e + r"\}", "\n\n", work, flags=re.S)
    work = re.sub(r"\\(section|subsection|subsubsection|paragraph|caption|title|author)\*?\s*(\[[^\]]*\])?\s*\{[^{}]*(\{[^{}]*\}[^{}]*)*\}",
                  "\n\n", work)
    for block in re.split(r"\n\s*\n", work):
        text = re.sub(r"\s+", " ", _plain(block)).strip()
        words = re.findall(r"[A-Za-z]+", text.replace(MATH_MARK.strip(), " "))
        if len(words) >= 12:
            key.paragraphs.append(text)
    plain_body = _plain(work)
    key.source_text = plain_body
    for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", plain_body):
        if "-" in w:
            key.hyphenated.add(w.lower())
            key.words.update(x.lower() for x in w.split("-"))
        else:
            key.words.add(w.lower())
    return key
