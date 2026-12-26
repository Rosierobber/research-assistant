from eval.latex_key import build_key
from eval.score import heading_scores, order_scores

TEX = r"""
\documentclass{article}
\begin{document}
\title{A Title}
\begin{abstract}
We study deep residual networks and show that they train well on many tasks without trouble at all.
\end{abstract}
\section{Introduction}
% a comment that must vanish
Deep networks are hard to train because of vanishing gradients, as noted by \cite{he2016}, and
we propose a state-of-the-art fix with $f(x)=x$ shortcuts that keep training stable and simple.

\input{sec2}
\begin{figure}\caption{Not body text at all, this caption should be dropped from paragraphs}\end{figure}
\bibliography{refs}
\end{document}
"""
SEC2 = r"""
\section{Related Work}
\subsection{Residual Learning}
Residual representations were used before in image recognition and vector quantization systems widely.
"""


def test_build_key(tmp_path):
    (tmp_path / "main.tex").write_text(TEX)
    (tmp_path / "sec2.tex").write_text(SEC2)
    key = build_key(tmp_path)
    assert key.headings == ["Abstract", "Introduction", "Related Work", "Residual Learning", "References"]
    assert len(key.paragraphs) == 3
    assert "comment" not in " ".join(key.paragraphs)
    assert "caption" not in " ".join(key.paragraphs)
    assert "state-of-the-art" in key.hyphenated
    assert "residual" in key.words


def test_scores():
    hs = heading_scores(["Introduction", "Related Work"], ["1 Introduction", "2. Related Work", "3 Extra"])
    assert hs["recall"].found == 2 and hs["precision"].found == 2 and hs["extra"] == ["3 Extra"]
    paras = ["alpha beta gamma delta epsilon zeta eta", "one two three four five six seven"]
    good = order_scores(paras, "alpha beta gamma delta epsilon zeta eta one two three four five six seven")
    bad = order_scores(paras, "one two three four five six seven alpha beta gamma delta epsilon zeta eta")
    assert good["adjacent_order"].rate == 1.0 and bad["adjacent_order"].rate == 0.0
    assert good["coverage"].found == 2
