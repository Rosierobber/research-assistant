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
             "verbatim", "tikzpicture", "wrapfigure", "minipage", "CCSXML")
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


_DEF_CMD = re.compile(r"\\(?:newcommand|renewcommand|providecommand|DeclareRobustCommand)\*?\s*"
                      r"\{?\\([A-Za-z]+)\}?\s*(?:\[(\d)\])?\s*(?:\[[^\]]*\])?\s*\{")
_DEF_TEX = re.compile(r"\\def\s*\\([A-Za-z]+)\s*((?:#\d)*)\s*\{")
_DEF_ENV = re.compile(r"\\(?:newenvironment|renewenvironment)\*?\s*\{([A-Za-z*]+)\}\s*(?:\[(\d)\])?\s*\{")
_DEF_NEWENVIRON = re.compile(r"\\NewEnviron\s*\{([A-Za-z*]+)\}\s*\{")


_SECTIONING = {"part", "chapter", "section", "subsection", "subsubsection", "paragraph",
               "subparagraph"}


def collect_definitions(tex: str) -> tuple[dict[str, tuple[int, str]], dict[str, tuple[str, str]]]:
    """User macros (name -> (number of arguments, body)) and environments (name -> (begin, end))."""
    macros: dict[str, tuple[int, str]] = {}
    envs: dict[str, tuple[str, str]] = {}
    for m in _DEF_CMD.finditer(tex):
        if m.group(1) in _SECTIONING:
            continue  # \renewcommand\paragraph{...} only changes how headings look
        body, _ = _balanced(tex, m.end() - 1)
        macros[m.group(1)] = (int(m.group(2) or 0), body)
    for m in _DEF_TEX.finditer(tex):
        body, _ = _balanced(tex, m.end() - 1)
        macros.setdefault(m.group(1), (m.group(2).count("#"), body))
    for m in _DEF_ENV.finditer(tex):
        begin, after = _balanced(tex, m.end() - 1)
        rest = tex[after:].lstrip()
        endcode = _balanced(rest, 0)[0] if rest.startswith("{") else ""
        envs[m.group(1)] = (begin, endcode)
    for m in _DEF_NEWENVIRON.finditer(tex):
        body, _ = _balanced(tex, m.end() - 1)
        before, _, after = body.partition("\\BODY")
        envs[m.group(1)] = (before, after)
    return macros, envs


def _strip_definitions(tex: str) -> str:
    """Remove the definitions themselves, so a macro's body (e.g. a caption kept in a
    \\newcommand) does not turn up as a paragraph where it is defined."""
    out, pos = [], 0
    spans = []
    for pat, groups in ((_DEF_CMD, 1), (_DEF_TEX, 1), (_DEF_NEWENVIRON, 1), (_DEF_ENV, 2)):
        for m in pat.finditer(tex):
            _, end = _balanced(tex, m.end() - 1)
            if groups == 2:  # \\newenvironment{name}{begin}{end}
                rest = tex[end:]
                stripped = rest.lstrip()
                if stripped.startswith("{"):
                    _, e2 = _balanced(stripped, 0)
                    end = end + (len(rest) - len(stripped)) + e2
            spans.append((m.start(), end))
    for start, end in sorted(spans):
        if start < pos:
            continue
        out.append(tex[pos:start])
        pos = end
    out.append(tex[pos:])
    return "".join(out)


def _args(tex: str, pos: int, n: int) -> tuple[list[str], int] | None:
    """Read n brace groups starting at pos (spaces allowed between them)."""
    out = []
    for _ in range(n):
        while pos < len(tex) and tex[pos] in " \t\n":
            pos += 1
        if pos >= len(tex) or tex[pos] != "{":
            return None
        inside, pos = _balanced(tex, pos)
        out.append(inside)
    return out, pos


def expand_macros(tex: str, extra_definitions: str = "") -> str:
    """Expand user macros (with or without arguments) and user environments, so the key
    reads like the PDF: \\newcommand{\\climb}{CLIMB} gives CLIMB, and a macro that throws its
    argument away, such as \\newcommand{\\eat}[1]{}, removes that text from the key.
    `extra_definitions` can hold class/style definitions that print fixed headings."""
    macros, envs = collect_definitions(tex)
    if extra_definitions:
        em, ee = collect_definitions(extra_definitions)
        for k, v in em.items():
            macros.setdefault(k, v)
        for k, v in ee.items():
            envs.setdefault(k, v)
    if not macros and not envs:
        return tex
    out = _strip_definitions(tex)
    for _ in range(4):  # macros that use other macros
        changed = False
        for name, (begin, endcode) in envs.items():
            b = "\\begin{" + name + "}"
            e = "\\end{" + name + "}"
            if b in out:
                out = out.replace(b, " " + begin + " ").replace(e, " " + endcode + " ")
                changed = True
        pieces = []
        pos = 0
        for m in re.finditer(r"\\([A-Za-z]+)(?![A-Za-z])", out):
            if m.start() < pos:
                continue
            name = m.group(1)
            if name not in macros:
                continue
            n, body = macros[name]
            got = _args(out, m.end(), n) if n else ([], m.end())
            if got is None:
                continue
            args, after = got
            if n == 0 and out.startswith("{}", after):
                after += 2
            text = body.replace("\\xspace", "")
            for k, a in enumerate(args, 1):
                text = text.replace(f"#{k}", a)
            pieces.append(out[pos:m.start()])
            pieces.append(" " + text + " ")
            pos = after
            changed = True
        if pieces:
            pieces.append(out[pos:])
            out = "".join(pieces)
        if not changed:
            break
    return out


def _printed_heading_definitions(src: Path) -> str:
    """Definitions from .sty/.cls files that print a fixed heading, e.g. a class whose
    \\appendix prints APPENDIX, or NeurIPS' ack environment. Only these are taken from
    class files, so the class's own sectioning commands are left alone."""
    keep = []
    files = list(src.rglob("*.sty")) + list(src.rglob("*.cls"))
    texts = []
    for f in files:
        try:
            texts.append(_strip_comments(f.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            continue
    main = find_main_tex(src)
    doc_opts = ""
    if main is not None:
        m = re.search(r"\\documentclass\s*(\[[^\]]*\])?", main.read_text(encoding="utf-8", errors="replace"))
        doc_opts = (m.group(1) or "") if m else ""
    two_col = "twocolumn" in doc_opts or any(re.search(r"\\twocolumn\s*\[|@twocolumntrue", t) for t in texts)
    for t in texts:
        macros, envs = collect_definitions(t)
        for name, (n, body) in macros.items():
            if re.search(r"\\if(?!@twocolumn)[a-zA-Z@]*", body):
                continue  # depends on a condition the key cannot settle (e.g. "if no concepts")
            if "\\if@twocolumn" in body:
                # the one condition the key can settle: is the paper set in two columns?
                cond = body.split("\\if@twocolumn", 1)[1]
                yes, _, no = cond.partition("\\else")
                body = yes if two_col else no.split("\\fi", 1)[0]
            if re.search(r"\\section\*?\s*\{[A-Za-z]", body) and "#" not in body and "\\if" not in body:
                keep.append("\\newcommand{\\%s}{%s}" % (name, body))
        for name, (begin, endcode) in envs.items():
            if re.search(r"\\if", begin):
                continue
            if re.search(r"\\section\*?\s*\{[A-Za-z]", begin) or \
                    any(re.search(r"\\%s(?![A-Za-z])" % re.escape(k), begin) for k in macros):
                keep.append("\\NewEnviron{%s}{%s\\BODY%s}" % (name, begin, endcode))
    return "\n".join(keep)


def _balanced(tex: str, start: int) -> tuple[str, int]:
    """tex[start] must be '{'. Returns (inside, index after closing brace)."""
    def escaped(i: int) -> bool:  # \\{ is a brace character, but \\\\{ is a line break then a group
        n = 0
        while i - 1 - n >= 0 and tex[i - 1 - n] == "\\":
            n += 1
        return n % 2 == 1

    depth = 0
    for i in range(start, len(tex)):
        c = tex[i]
        if c == "{" and not escaped(i):
            depth += 1
        elif c == "}" and not escaped(i):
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
    t = re.sub(r"\\label\*?\{[^}]*\}", " ", t)
    # commands whose arguments are settings or file names, never printed text
    t = re.sub(r"\\(bibliography|bibliographystyle|setlength|addtolength|setcounter|addtocounter|vspace|hspace|"
               r"includegraphics|usepackage|input|include|graphicspath|definecolor|newlength|ccsdesc|"
               r"setcitestyle|hypersetup|pagestyle|thispagestyle)\*?(\[[^\]]*\])?(\{[^{}]*\})+", " ", t)
    # references, citations, footnotes and links print as numbers or marks in the PDF: mark the
    # spot so no anchor spans it
    t = re.sub(r"\\(cite[a-z]*|newcite|ref|eqref|autoref|cref|Cref|pageref|footnote|footnotetext|url|href)\*?"
               r"(\[[^\]]*\])*\{[^}]*\}(\{[^}]*\})?", MATH_MARK, t)
    t = re.sub(r"\\(begin|end)\s*\{[^}]*\}(\[[^\]]*\])?", " ", t)
    t = re.sub(r"\\(textbf|textit|emph|textsc|texttt|textrm|mathrm|underline|text)\{", "{", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = t.replace("~", " ").replace("{", "").replace("}", "")
    t = t.replace("``", '"').replace("''", '"').replace("---", " ").replace("--", "-")
    t = re.sub(r"\\.", " ", t)
    return re.sub(r"[ \t]+", " ", t)


def _appendix_page_heading(tex: str) -> str:
    """The appendix package with its "page" option prints a title ("Appendices", or the name
    set with \\renewcommand\\appendixpagename) where the appendices begin."""
    m = re.search(r"\\usepackage\s*\[([^\]]*)\]\s*\{appendix\}", tex)
    if not m or "page" not in [o.strip() for o in m.group(1).split(",")]:
        return tex
    n = re.search(r"\\renewcommand\s*\{?\\appendixpagename\}?\s*\{([^{}]*)\}", tex)
    name = n.group(1).strip() if n else "Appendices"
    for start in ("\\begin{appendices}", "\\appendixpage"):
        k = tex.find(start, tex.find("\\begin{document}"))
        if k >= 0:
            return tex[:k] + "\\section*{" + name + "}" + tex[k:]
    return tex


# Commands whose text is not a body paragraph: headings and captions, and the title and author
# blocks, which print in the title area or as a footnote, not where they stand in the source.
_OWN_PLACE_COMMANDS = ("section", "subsection", "subsubsection", "paragraph", "caption", "title",
                       "author", "institute", "icmlauthor", "icmlaffiliation", "icmlcorrespondingauthor",
                       "affiliation", "thanks")


def _drop_commands(tex: str, names: tuple[str, ...]) -> str:
    """Remove each command with all its brace arguments (nested braces are handled)."""
    pat = re.compile(r"\\(" + "|".join(names) + r")\*?\s*(\[[^\]]*\])?\s*(?=\{)")
    out, pos = [], 0
    for m in pat.finditer(tex):
        if m.start() < pos:
            continue
        end = m.end()
        while end < len(tex) and tex[end] == "{":
            _, end = _balanced(tex, end)
            while end < len(tex) and tex[end] in " \t":
                end += 1
        out.append(tex[pos:m.start()])
        out.append("\n\n")
        pos = end
    out.append(tex[pos:])
    return "".join(out)


def build_key(src_dir: str | Path) -> LatexKey:
    src = Path(src_dir)
    main = find_main_tex(src)
    if main is None:
        raise FileNotFoundError(f"No main .tex file with \\documentclass in {src}")
    tex = _read_with_inputs(main, main.parent)
    tex = _appendix_page_heading(tex)
    has_abstract = "\\begin{abstract}" in tex.split("\\end{document}")[0]
    tex = expand_macros(tex, _printed_heading_definitions(src))
    body_start = tex.find("\\begin{document}")
    body = tex[body_start:] if body_start >= 0 else tex
    end = body.find("\\end{document}")
    if end >= 0:
        body = body[:end]
    key = LatexKey(main_file=str(main))

    # headings, in order
    for m in re.finditer(r"\\(section|subsection|subsubsection|paragraph)\*?\s*(\[[^\]]*\])?\s*\{", body):
        inside, _ = _balanced(body, m.end() - 1)
        title = re.sub(r"\s+", " ", _plain(inside)).strip()
        if m.group(1) == "paragraph":
            # run-in \\paragraph labels belong to their section; only the acknowledgements
            # are a separate, visible part of the paper (decision recorded in PROGRESS.md)
            if not re.match(r"acknowledg", title, re.I):
                continue
            title = title.rstrip(".:")
        if title:
            key.headings.append(title)
    if has_abstract and not any(h.lower() == "abstract" for h in key.headings):
        key.headings.insert(0, "Abstract")
    if re.search(r"\\bibliography\{|\\begin\{thebibliography\}", body):
        key.headings.append("References")

    # body paragraphs
    work = body
    for env in DROP_ENVS:
        e = re.escape(env)
        work = re.sub(r"\\begin\{" + e + r"\}.*?\\end\{" + e + r"\}", "\n\n", work, flags=re.S)
    work = _drop_commands(work, _OWN_PLACE_COMMANDS)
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
